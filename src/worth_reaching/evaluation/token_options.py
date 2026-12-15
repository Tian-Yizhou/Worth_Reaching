"""Train and evaluate the full method on a tokenized task, in one run.

The six stages run in order, each on the frozen outputs of the ones before: the
encoder E (masked latent prediction, variance-covariance, outcome supervision), the
predictor P and the residual flow F on frozen latents, the latent-goal executor, the
offline option value from hindsight options, and the online correction from the
executor's attempts on training resets. A finished world model can be reused with
`world_model`, so the downstream stages can be repeated on the same E, P and F.

Evaluation follows the Maze2D and Scene option runs: every arm plays the same
development resets. A reset comes with a goal observation from the task's own
demonstrator (the BabyAI bot, the Craftax expert), as OGBench gives goal observations;
the planner never sees the demonstrator's route. Direct pursuit of the encoded goal
with the latent executor isolates the executor.
"""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from hashlib import sha256
from importlib import import_module
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from worth_reaching.data.artifacts import code_revision, write_json
from worth_reaching.data.ogbench import StateArchive, load_state_archive
from worth_reaching.evaluation import options as shared
from worth_reaching.evaluation.abstraction import (
    AbstractConfig,
    earlier_abstraction,
    fit_abstraction,
    load_abstraction,
    save_abstraction,
)
from worth_reaching.evaluation.options import OFFLINE, ONLINE, OptionRunConfig
from worth_reaching.models.continuous_completion import (
    LEGACY_COMPLETION,
    BudgetedCompletionConfig,
    LearnedCompletion,
    fit,
    label_outcomes,
    observation_statistics,
)
from worth_reaching.models.gcivl import GCIVL, GCIVLConfig, fit_gcivl
from worth_reaching.models.option_value import (
    LEGACY_VALUE,
    NEVER,
    fit_option_value,
    label_options,
    restore_option_value,
    value_range,
)
from worth_reaching.models.training import (
    describe,
    load_weights,
    restore_weights,
    save_weights,
    stream_seed,
    weights,
)
from worth_reaching.planning.options import OptionPlanner, surprise_threshold
from worth_reaching.planning.paths import PathFollower

SCHEMA = "token_options_v1"
WEIGHTS_FILE = "weights.pt"
SEED_BASE = {"train": 9001, "dev": 43001, "test": 83001}
"""Online training resets start at 9001, above the archive's demonstration resets
(1 to 5000) and below the development resets."""


def evaluation_seeds(
    split: str, repeats: int, online: dict, archive: str, demonstrations: int
) -> list[int]:
    """The resets an evaluation plays. `dev` and `test` are held out. `train` is the
    last online round's training resets, which the online value was fitted on, and
    `archive` the resets of the training demonstrations, which the world model, the
    executor and the offline value were fitted on."""
    if split == "train":
        if online["rounds"] < 1 or repeats > online["episodes"]:
            raise ValueError("--eval-split train plays the last round's resets")
        begin = SEED_BASE["train"] + (online["rounds"] - 1) * online["episodes"]
        return list(range(begin, begin + repeats))
    if split == "archive":
        with np.load(archive) as stored:
            if "seeds" not in stored.files:
                raise ValueError(f"{archive} does not record its resets")
            seeds = stored["seeds"][:demonstrations]
        if repeats > len(seeds):
            raise ValueError("The archive has fewer training demonstrations")
        return [int(seed) for seed in seeds[:repeats]]
    return list(range(SEED_BASE[split], SEED_BASE[split] + repeats))


@dataclass(frozen=True, slots=True)
class TokenTask:
    archive: str
    observation_size: int
    action_size: int
    tokenizer: str
    action_limit: int
    module: str
    """Task module with `reached` and `GoalTask`."""
    arguments: tuple = ()

    def goal_task(self):
        return import_module(self.module).GoalTask(*self.arguments)

    @property
    def reached(self):
        return import_module(self.module).reached


BABYAI = "worth_reaching.tasks.babyai.environment"
TASKS = {
    "babyai-keycorridor": TokenTask(
        "results/datasets/babyai/keycorridor/train.npz", 148, 7, "babyai", 270,
        BABYAI, ("keycorridor",),
    ),
    "babyai-unlockpickup": TokenTask(
        "results/datasets/babyai/unlockpickup/train.npz", 148, 7, "babyai", 576,
        BABYAI, ("unlockpickup",),
    ),
    "babyai-keycorridor-large": TokenTask(
        "results/datasets/babyai/keycorridor-large/train.npz", 148, 7, "babyai", 1080,
        BABYAI, ("keycorridor-large",),
    ),
    "craftax": TokenTask(
        "results/datasets/craftax/train.npz", 1345, 17, "craftax", 300,
        "worth_reaching.tasks.craftax.environment", (300,),
    ),
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class TokenOptionConfig(OptionRunConfig):
    completion: BudgetedCompletionConfig = field(
        default_factory=lambda: BudgetedCompletionConfig(
            backbone="transformer", representation="predictive", latent_size=64
        )
    )
    executor: GCIVLConfig = field(
        default_factory=lambda: GCIVLConfig(
            updates=300_000, normalize_goals=True, success="task", discrete=True
        )
    )
    validation_episodes: float = 0.05
    max_trajectories: int | None = None


def _split(archive: StateArchive, share: float):
    """Hold out the last episodes for predictor validation."""
    count = max(1, int(len(archive.ends) * share))
    cut = int(archive.ends[-count - 1]) + 1

    def part(begin: int, stop: int) -> StateArchive:
        ends = archive.ends[(archive.ends >= begin) & (archive.ends < stop)] - begin
        finals = np.zeros(stop - begin, dtype=bool)
        finals[ends] = True
        return StateArchive(
            archive.observations[begin:stop],
            archive.actions[begin:stop],
            ends,
            np.flatnonzero(~finals),
            archive.fingerprint,
        )

    return part(0, cut), part(cut, len(archive.observations))


def _windows(archive, config: BudgetedCompletionConfig, size, rng):
    return archive.sample_windows(
        rng,
        size,
        history=config.history,
        queries=config.queries,
        max_horizon=config.max_horizon,
        max_action_budget=config.max_action_budget,
    )


def train_world_model(task: TokenTask, train, validation, config, out: Path):
    completion = config.completion
    rng = np.random.default_rng([completion.seed, 800])
    outcomes = label_outcomes(
        train,
        task.reached,
        completion.outcome_pairs,
        max_budget=task.action_limit,
        rng=np.random.default_rng([completion.seed, 804]),
    )
    mean, scale = observation_statistics(train.observations, completion)
    return fit(
        _windows(train, completion, completion.windows, rng),
        _windows(validation, completion, 512, np.random.default_rng(801)),
        mean,
        scale,
        completion,
        out / "checkpoints",
        outcomes=outcomes,
    )


def world_model_weights(model: LearnedCompletion) -> dict:
    return {
        **model.weights,
        "mean": model.mean,
        "scale": model.scale,
        "flow_scale": model.flow_scale.numpy(),
    }


def _one_hot(executor, action_size: int):
    if not executor.config.discrete:
        return executor.act

    def act(observation, latent):
        return np.eye(action_size, dtype=np.float32)[
            int(executor.act(observation, latent))
        ]

    return act


_WORKER: dict = {}


def _start_worker(
    task_name,
    completion,
    executor,
    values,
    arm_configs,
    online=None,
    bank=None,
    path=None,
):
    torch.set_num_threads(1)
    task = TASKS[task_name]
    act = _one_hot(executor, task.action_size)
    _WORKER.update(
        follower=None if path is None else PathFollower(path, act),
        bank=bank,
        task=task,
        env=task.goal_task(),
        completion=completion,
        act=act,
        values=values,
        arms=arm_configs,
        online=online,
    )


def rollout(env, seed: int, limit: int, policy, keep=None):
    """Play one episode; with `keep`, also return the planner's decisions kept for
    restored trials, each with the environment's state before it."""
    observation, goal = env.reset(seed)
    trajectory, first, branches = [observation], None, []
    for step in range(1, limit + 1):
        decisions = len(policy.log.decisions) if keep else 0
        action = policy(observation, goal)
        if keep and len(policy.log.decisions) > decisions and keep():
            branches.append(shared.branch_point(policy, env.snapshot(), observation))
        outcome = env.step(action)
        observation = outcome.observation
        trajectory.append(observation)
        if outcome.success and first is None:
            first = step
        if outcome.done:
            break
    if keep:
        return goal, step, first, np.stack(trajectory), branches
    return goal, step, first, np.stack(trajectory)


def _step(env):
    def step(action):
        outcome = env.step(action)
        return outcome.observation, outcome.success, outcome.done

    return step


def _play(batch: list[tuple[str, int]], collect: bool = False):
    worker, rows, collected, trials = _WORKER, [], [], []
    limit = worker["task"].action_limit
    for arm, seed in batch:
        value, setting = worker["arms"][arm]
        key = stream_seed(
            worker["completion"].config.seed, seed, list(worker["arms"]).index(arm)
        )
        policy = OptionPlanner(
            worker["completion"],
            worker["values"][value],
            worker["act"],
            key,
            limit,
            setting,
            action_size=worker["task"].action_size,
            bank=worker["bank"],
            follower=worker["follower"],
        )
        online = worker.get("online")
        keep = shared.branching(online, arm, key) if collect else None
        env = worker["env"]
        goal, steps, first, trajectory, *kept = rollout(env, seed, limit, policy, keep)
        row = shared.record(arm, seed, None, policy, first is not None, steps, first)
        if collect:
            more, tried, spent = shared.collect_episode(
                arm,
                policy,
                trajectory,
                goal,
                first,
                limit,
                online,
                kept[0] if kept else (),
                env.restore,
                _step(env),
                worker["act"],
                worker["follower"],
            )
            collected += more
            trials += tried
            row["trial_steps"] = spent
        rows.append(row)
    return rows, collected, trials


def _map(
    task_name,
    completion,
    executor,
    values,
    arm_configs,
    planned,
    workers,
    collect,
    online=None,
    bank=None,
    path=None,
):
    shards = [planned[index::workers] for index in range(workers)]
    with ProcessPoolExecutor(
        len(shards),
        mp_context=get_context("spawn"),
        initializer=_start_worker,
        initargs=(
            task_name,
            completion,
            executor,
            values,
            arm_configs,
            online,
            bank,
            path,
        ),
    ) as pool:
        results = list(pool.map(partial(_play, collect=collect), shards))
    return (
        [row for shard, _, _ in results for row in shard],
        [attempt for _, shard, _ in results for attempt in shard],
        [trial for _, _, shard in results for trial in shard],
    )


def run(
    task_name: str,
    out: Path,
    config: TokenOptionConfig,
    *,
    split: str = "dev",
    repeats: int = 64,
    workers: int = 8,
    world_model: Path | None = None,
    reuse_executor: bool = False,
    archive_path: Path | None = None,
    trained: Path | None = None,
    arm_names: tuple[str, ...] | None = None,
    abstraction: AbstractConfig | None = None,
) -> dict:
    """Train every stage and evaluate, or evaluate the models and values of `trained`
    (an earlier run with the same recipe). `arm_names` evaluates only those arms.
    `abstraction` adds an abstract world model for subgoals and values and a path
    model the executor follows (`evaluation/abstraction.py`); the full world model and
    the executor are trained or kept as without it."""
    task = TASKS[task_name]
    if archive_path is not None:
        task = replace(task, archive=str(archive_path))
    completion = config.completion
    if completion.tokenizer != task.tokenizer or (
        completion.max_action_budget != task.action_limit
    ):
        raise ValueError("The completion config must match the task's tokens and limit")
    out.mkdir(parents=True, exist_ok=False)
    archive = load_state_archive(
        Path(task.archive),
        observation_size=task.observation_size,
        action_size=task.action_size,
        max_trajectories=config.max_trajectories,
    )
    train, validation = _split(archive, config.validation_episodes)
    if reuse_executor and world_model is None:
        raise ValueError("--reuse-executor needs --world-model")
    if trained is not None and world_model is not None:
        raise ValueError("Reuse either a trained run or a world model")
    if trained is not None:
        return _evaluate_trained(
            task_name,
            task,
            train,
            validation,
            out,
            config,
            trained,
            split=split,
            repeats=repeats,
            workers=workers,
            arm_names=arm_names,
            abstraction=abstraction,
        )
    if world_model is None:
        model = train_world_model(task, train, validation, config, out)
    else:
        earlier = load_weights(world_model / WEIGHTS_FILE)
        model = LearnedCompletion.from_weights(completion, earlier["completion"])
    surprise = surprise_threshold(
        model,
        _windows(validation, completion, 512, np.random.default_rng(801)),
        stream_seed(completion.seed, 7200),
        config.surprise_quantile,
    )
    latents = model.encode_observations(train.observations)
    seed = completion.seed
    if reuse_executor:
        recipe = json.loads((world_model / "manifest.json").read_text())["recipe"]
        if recipe["executor"] != json.loads(json.dumps(asdict(config.executor))):
            raise ValueError(f"The executor recipe differs from {world_model}")
        executor = restore_weights(
            GCIVL(
                task.observation_size,
                latents.shape[-1],
                task.action_size,
                config.executor,
            ),
            earlier["executor"],
        )
    else:
        executor = fit_gcivl(
            train,
            task.action_size,
            config.executor,
            seed=seed,
            out=out / "checkpoints" / "executor",
            goal_features=latents,
            reached=task.reached if config.executor.success == "task" else None,
        )
    full, path, abstract_entry = model, None, None
    if abstraction is not None:
        model, path = fit_abstraction(
            full,
            _windows(
                train,
                completion,
                completion.windows,
                np.random.default_rng([seed, 800]),
            ),
            _windows(validation, completion, 512, np.random.default_rng(801)),
            train,
            task.reached,
            task.action_limit,
            abstraction,
            out / "checkpoints",
        )
        abstract_entry = save_abstraction(out, model, path, abstraction)
        surprise = surprise_threshold(
            model,
            _windows(validation, completion, 512, np.random.default_rng(801)),
            stream_seed(seed, 7200),
            config.surprise_quantile,
        )
        latents = model.encode_observations(train.observations)
    options = label_options(
        train,
        task.reached,
        config.value.options,
        max_budget=task.action_limit,
        max_horizon=completion.max_horizon,
        queries=completion.queries,
        config=config.value,
        rng=np.random.default_rng([seed, 7100]),
    )
    offline = fit_option_value(
        options,
        latents,
        task.action_limit,
        config.value,
        seed=seed,
        out=out / "checkpoints" / "value",
    )
    collection = config.collection_arms(surprise)
    episodes = config.online.episodes

    def collect(value, index):
        begin = SEED_BASE["train"] + index * episodes
        planned = [
            (arm, s) for s in range(begin, begin + episodes) for arm in collection
        ]
        return _map(
            task_name,
            model,
            executor,
            {ONLINE: value},
            collection,
            planned,
            workers,
            True,
            config.online,
            path=path,
        )

    online, rounds = shared.correct(
        collect,
        offline,
        options,
        latents,
        task.action_limit,
        config,
        seed=lambda index: stream_seed(seed, 7300, index),
        out=out,
    )
    values = {OFFLINE: offline, ONLINE: online}
    save_weights(
        out / WEIGHTS_FILE,
        {"completion": world_model_weights(full), "executor": weights(executor)}
        | {name: weights(value) for name, value in values.items()},
    )
    labels = {
        "labeled_options": int(len(options.first)),
        "labeled_goal_reached_share": float((options.first < NEVER).mean()),
        "offline_value_range": value_range(
            offline.eval(), options, latents, config.eval_costs[-1]
        ),
    }
    return _evaluate(
        task_name,
        task,
        train,
        model,
        executor,
        values,
        config,
        out,
        surprise=surprise,
        labels=labels,
        rounds=rounds,
        provenance={
            "world_model": str(world_model) if world_model else None,
            "reused_executor": reuse_executor,
            "trained_run": None,
            "recipe": _recipe(config),
            "weights_sha256": sha256((out / WEIGHTS_FILE).read_bytes()).hexdigest(),
            "abstraction": abstract_entry,
        },
        split=split,
        repeats=repeats,
        workers=workers,
        arm_names=arm_names,
        path=path,
    )


def _recipe(config: TokenOptionConfig) -> dict:
    return json.loads(
        json.dumps(
            {
                "completion": asdict(config.completion),
                "executor": asdict(config.executor),
                **config.recipe,
            }
        )
    )


def _evaluate_trained(
    task_name,
    task,
    train,
    validation,
    out,
    config,
    trained,
    abstraction=None,
    **evaluation,
) -> dict:
    """Evaluate the world model, executor and values of an earlier run."""
    manifest = json.loads((trained / "manifest.json").read_text())
    if manifest.get("schema") != SCHEMA or manifest["task"] != task_name:
        raise ValueError(f"Expected a token-options run of {task_name} in {trained}")
    saved, recipe = manifest["recipe"], _recipe(config)
    if (
        LEGACY_COMPLETION | saved["completion"] != recipe["completion"]
        or saved["executor"] != recipe["executor"]
        or LEGACY_VALUE | saved["value"] != recipe["value"]
    ):
        raise ValueError(f"The recipe differs from {trained}")
    if manifest["archive_sha256"] != train.fingerprint:
        raise ValueError(f"{trained} was trained on a different archive")
    completion = config.completion
    earlier = load_weights(trained / WEIGHTS_FILE)
    model = LearnedCompletion.from_weights(completion, earlier["completion"])
    executor = restore_weights(
        GCIVL(
            task.observation_size,
            completion.latent_size,
            task.action_size,
            config.executor,
        ),
        earlier["executor"],
    )
    entry = earlier_abstraction(trained, abstraction is not None)
    path = None
    if entry is not None:
        model, path = load_abstraction(entry, model)
    values = {
        name: restore_option_value(
            completion.latent_size, task.action_limit, config.value, earlier[name]
        )
        for name in (OFFLINE, ONLINE)
    }
    surprise = surprise_threshold(
        model,
        _windows(validation, completion, 512, np.random.default_rng(801)),
        stream_seed(completion.seed, 7200),
        config.surprise_quantile,
    )
    return _evaluate(
        task_name,
        task,
        train,
        model,
        executor,
        values,
        config,
        out,
        surprise=surprise,
        labels=manifest["labels"],
        rounds=manifest["rounds"],
        provenance={
            "world_model": manifest["world_model"],
            "reused_executor": manifest["reused_executor"],
            "trained_run": str(trained),
            "recipe": saved,
            "weights_sha256": manifest["weights_sha256"],
            "abstraction": entry,
        },
        path=path,
        **evaluation,
    )


def _evaluate(
    task_name,
    task,
    train,
    model,
    executor,
    values,
    config,
    out,
    *,
    surprise,
    labels,
    rounds,
    provenance,
    split,
    repeats,
    workers,
    arm_names,
    path=None,
) -> dict:
    """Play every arm on the evaluation resets and write the manifest and summary.
    `model` is the world model the values read: the abstract one with a `path`."""
    evaluated = replace(config, planner=replace(config.planner, surprise=surprise))
    every = shared.option_arms(evaluated, (), floor=True)
    arm_configs = shared.select_arms(every, arm_names)
    bank = None
    if any(setting.snap for _, setting in arm_configs.values()):
        bank = shared.archive_bank(
            model.encode_observations,
            train.observations,
            config.bank,
            config.completion.seed,
        )
    seeds = evaluation_seeds(
        split, repeats, provenance["recipe"]["online"], task.archive, len(train.ends)
    )
    write_json(
        out / "manifest.json",
        {
            "schema": SCHEMA,
            "task": task_name,
            "task_spec": asdict(task),
            "archive_sha256": train.fingerprint,
            **provenance,
            "labels": labels,
            "rounds": rounds,
            "surprise_threshold": surprise,
            "bank": None if bank is None else len(bank),
            "action_limit": task.action_limit,
            "split": split,
            "seeds": seeds,
            "arms": {
                name: {"value": value, "planner": asdict(setting)}
                for name, (value, setting) in arm_configs.items()
            },
            "compute": {**describe(), "eval_workers": workers},
            "code_revision": code_revision(),
        },
    )
    planned = [(arm, s) for s in seeds for arm in arm_configs]
    rows, *_ = _map(
        task_name,
        model,
        executor,
        values,
        every,
        planned,
        workers,
        False,
        bank=bank,
        path=path,
    )
    rows.sort(key=lambda row: (row["arm"], row["seed"]))
    with gzip.open(out / "attempts.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    summary = {
        "labels": labels,
        "rounds": rounds,
        "surprise_threshold": surprise,
        "evaluation_environment_steps": sum(row["steps"] for row in rows),
        **shared.summarize(rows),
    }
    write_json(out / "summary.json", summary)
    return summary
