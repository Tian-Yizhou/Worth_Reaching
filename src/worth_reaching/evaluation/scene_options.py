"""Plan with latent options and a budget-conditioned value in Scene.

Other manipulation tasks come through their task adapter (`adapters/`), which supplies
the demonstrations, the success test, the action limit and the evaluation episodes.

A `scene-regions` run supplies the world model and the latent-goal GCIVL executor, and
its `scene-executor` run supplies the observation-goal executor for direct execution.
This runner fits the option value on hindsight options from the Scene archive, whose
terminal success is the official scene predicate, or reuses it from an earlier run.
Online rounds run the planner on training resets of the evaluated tasks, or of other
tasks to measure transfer, with seeds disjoint from the development and test resets,
and continue fitting the value on the executor's attempts. The environment steps they
use are reported with each round. A correction can also continue an earlier run's
online value on new tasks.

Each arm then plays the official development resets in closed loop. Scene has no
privileged path planner, so direct execution is the only bound.

With `abstraction`, the run keeps the scene-regions world model and executor and adds
an abstract world model and a path model (`evaluation/abstraction.py`): the values,
candidates and goal live in the abstract latent, and the executor follows a generated
path to each chosen subgoal (`planning/paths.py`). With `realize` as well, no path
model is trained: each chosen subgoal is realized as a trajectory in the state space,
which a tracker follows (`evaluation/realization.py`), and the goal is pursued by the
original latent-goal executor from its full encoding.
"""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from worth_reaching.adapters.base import TaskAdapter
from worth_reaching.data.artifacts import code_revision, write_json
from worth_reaching.evaluation import options as shared
from worth_reaching.evaluation.abstraction import (
    AbstractConfig,
    RegionExecutorConfig,
    earlier_abstraction,
    earlier_region_executor,
    fit_abstraction,
    fit_region_executor,
    load_abstraction,
    load_region_executor,
    region_entry,
    reused_abstraction,
    save_abstraction,
    save_region_executor,
)
from worth_reaching.evaluation.options import (
    OFFLINE,
    ONLINE,
    OptionRunConfig,
    option_arms,
)
from worth_reaching.evaluation.realization import (
    RealizeConfig,
    earlier_realizer,
    fit_realizer,
    load_realizer,
    realizer_entry,
    save_realizer,
)
from worth_reaching.evaluation.scene_regions import load_executor
from worth_reaching.models.continuous_completion import (
    CompletionConfig,
    LearnedCompletion,
    PredictorStopping,
)
from worth_reaching.models.gcivl import GCIVL, GCIVLConfig
from worth_reaching.models.option_value import (
    LEGACY_VALUE,
    NEVER,
    fit_option_value,
    label_options,
    restore_option_value,
    value_range,
)
from worth_reaching.models.training import (
    WEIGHTS_FILE,
    describe,
    load_weights,
    restore_weights,
    save_weights,
    stream_seed,
    weights,
)
from worth_reaching.planning.options import OptionPlanner, surprise_threshold
from worth_reaching.planning.paths import PathFollower
from worth_reaching.tasks.ogbench_manipulation.spec import (
    ACTION_SIZE,
    BENCHMARKS,
    SEED_OFFSETS,
)

SCHEMA = "scene_options_v1"
OPTION_WEIGHTS = "option-weights.pt"
TRAIN_SEED_OFFSET = SEED_OFFSETS["train"]
"""Training resets start here, between the development and test seed ranges."""


@dataclass(frozen=True, slots=True)
class SceneOptionConfig(OptionRunConfig):
    def __post_init__(self) -> None:
        OptionRunConfig.__post_init__(self)
        if self.online.rounds * self.online.episodes > (
            SEED_OFFSETS["test"] - TRAIN_SEED_OFFSET
        ):
            raise ValueError("Keep training resets below the test seeds")


def training_starts(
    played: list[int], online: dict, tasks: tuple[int, ...], repeats: int, first: int
) -> list[tuple[int, int]]:
    """The last online round's training resets of each of `tasks`, `repeats` each:
    starts the online value was fitted on. Training resets start at seed `first` and
    cycle through the tasks `played`, one task per seed."""
    rounds, episodes = online["rounds"], online["episodes"]
    if rounds < 1:
        raise ValueError("--eval-split train needs online rounds")
    begin = first + (rounds - 1) * episodes
    seeds: dict[int, list[int]] = {task: [] for task in tasks}
    for episode in range(episodes):
        task = played[episode % len(played)]
        if task in seeds:
            seeds[task].append(begin + episode)
    if any(len(found) < repeats for found in seeds.values()):
        raise ValueError("The last round has fewer training resets of some task")
    return [(task, seed) for task in tasks for seed in seeds[task][:repeats]]


def load_regions(run: Path) -> tuple[LearnedCompletion, GCIVL, dict]:
    """The world model and latent-goal executor of a scene-regions run."""
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest.get("schema") != "scene_regions_v1":
        raise ValueError(f"Expected a scene-regions run in {run}")
    saved = manifest["regions"]
    settings = dict(saved["completion"])
    if settings.get("predictor_stopping") is not None:
        settings["predictor_stopping"] = PredictorStopping(
            **settings["predictor_stopping"]
        )
    values = load_weights(run / WEIGHTS_FILE)
    completion = LearnedCompletion.from_weights(CompletionConfig(**settings), values)
    executor_config = GCIVLConfig(**saved["latent_executor"])
    executor = GCIVL(
        BENCHMARKS[manifest["environment"]].observation_size,
        completion.config.latent_size,
        ACTION_SIZE,
        executor_config,
    )
    restore_weights(executor, values["latent_executor"])
    return completion, executor, manifest


def arms(config: SceneOptionConfig) -> dict[str, shared.Arm]:
    return option_arms(config, (shared.DIRECT,), floor=True)


def _load(
    trained: Path,
    regions_sha: str,
    latent_size: int,
    limit: int,
    config: SceneOptionConfig,
    names: tuple[str, ...] = (OFFLINE, ONLINE),
):
    manifest = json.loads((trained / "manifest.json").read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"Expected a scene-options run in {trained}")
    # Evaluation depends on the value only, not on how its attempts were collected;
    # the manifest keeps the earlier run's full recipe.
    if LEGACY_VALUE | manifest["recipe"]["value"] != config.recipe["value"]:
        raise ValueError(f"The value recipe differs from {trained}")
    if manifest["regions_weights_sha256"] != regions_sha:
        raise ValueError(f"{trained} was trained on a different scene-regions run")
    values = load_weights(trained / OPTION_WEIGHTS)
    restored = {
        name: restore_option_value(latent_size, limit, config.value, values[name])
        for name in names
    }
    return restored, manifest["rounds"], manifest["labels"], manifest["recipe"]


_WORKER: dict = {}


def _start_worker(
    completion,
    executor,
    latent_executor,
    values,
    arm_configs,
    adapter,
    online=None,
    bank=None,
    path=None,
    realizer=None,
):
    torch.set_num_threads(1)
    follower = realizer
    if follower is None and path is not None:
        follower = PathFollower(path, latent_executor.act)
    _WORKER.update(
        follower=follower,
        bank=bank,
        env=adapter.episodes(),
        completion=completion,
        executor=executor,
        latent_executor=latent_executor,
        values=values,
        arms=arm_configs,
        limit=adapter.action_limit,
        online=online,
    )


def _policy(arm: str, task: int, seed: int):
    worker = _WORKER
    value, setting = worker["arms"][arm]
    if setting == shared.DIRECT:
        return worker["executor"].act
    completion = worker["completion"]
    return OptionPlanner(
        completion,
        worker["values"][value],
        worker["latent_executor"].act,
        stream_seed(
            completion.config.seed, task, seed, shared.stream_index(worker["arms"], arm)
        ),
        worker["limit"],
        setting,
        action_size=ACTION_SIZE,
        bank=worker["bank"],
        follower=worker["follower"],
    )


def _play(batch: list[tuple[str, int, int]], collect: bool = False):
    env, limit = _WORKER["env"], _WORKER["limit"]
    online = _WORKER.get("online")
    rows, collected, trials = [], [], []
    for arm, task, seed in batch:
        observation, goal = env.reset(task, seed)
        policy = _policy(arm, task, seed)
        keep = (
            shared.branching(online, arm, policy.key)
            if collect and isinstance(policy, OptionPlanner)
            else None
        )
        trajectory = [observation]
        actions, branches = [], []
        success, step = False, 0
        for step in range(1, limit + 1):
            decisions = len(policy.log.decisions) if keep else 0
            action = policy(observation, goal)
            if keep and len(policy.log.decisions) > decisions and keep():
                # Restored later by replaying the actions so far from the reset.
                branches.append(shared.branch_point(policy, len(actions), observation))
            observation, success, done = env.step(action)
            actions.append(np.asarray(action, dtype=np.float32))
            trajectory.append(observation)
            if success or done:
                break
        first = step if success else None
        row = shared.record(arm, seed, task, policy, success, step, first)
        if collect:

            def restore(count, task=task, seed=seed, actions=actions):
                env.reset(task, seed)
                for action in actions[:count]:
                    env.step(action)

            more, tried, spent = shared.collect_episode(
                arm,
                policy,
                np.stack(trajectory),
                goal,
                first,
                limit,
                online,
                branches,
                restore,
                env.step,
                _WORKER["latent_executor"].act,
                _WORKER["follower"],
            )
            collected += more
            trials += tried
            row["trial_steps"] = spent
        rows.append(row)
    return rows, collected, trials


def _pool(
    workers,
    completion,
    executor,
    latent_executor,
    values,
    arm_configs,
    adapter,
    online=None,
    bank=None,
    path=None,
    realizer=None,
):
    return ProcessPoolExecutor(
        workers,
        mp_context=get_context("spawn"),
        initializer=_start_worker,
        initargs=(
            completion,
            executor,
            latent_executor,
            values,
            arm_configs,
            adapter,
            online,
            bank,
            path,
            realizer,
        ),
    )


def _shards(planned: list, workers: int) -> list[list]:
    return [planned[index::workers] for index in range(min(workers, len(planned)))]


def run(
    adapter: TaskAdapter,
    regions_run: Path,
    out: Path,
    config: SceneOptionConfig,
    *,
    split: str,
    tasks: tuple[int, ...],
    repeats: int,
    offset: int = 0,
    workers: int = 1,
    trained: Path | None = None,
    offline_from: Path | None = None,
    online_from: Path | None = None,
    train_tasks: tuple[int, ...] | None = None,
    arm_names: tuple[str, ...] | None = None,
    abstraction: AbstractConfig | None = None,
    region_executor: RegionExecutorConfig | None = None,
    realize: RealizeConfig | None = None,
) -> dict:
    """Fit, correct and evaluate the values, or evaluate those of `trained`.

    `offline_from` reuses the offline value of an earlier run and repeats only the
    online correction, so two corrections can start from the same prior.
    `online_from` keeps an earlier run's offline value and continues its online
    value with new rounds, so a correction on some tasks can be carried to others.
    The online rounds play `train_tasks` (default: the evaluated `tasks`).
    `arm_names` evaluates only those arms. `abstraction` adds the abstract world
    model and the path model, trained here or kept from the reused run.
    `region_executor` (with `abstraction`) replaces the path model and the latent
    executor with an executor of abstract goals, trained here, taken from its
    `source`, or kept from the reused run. `realize` (with `abstraction`) replaces
    the path model with a realization model and tracker in the state space, trained
    here, taken from its `source`, or kept from the reused run.
    """
    if offset and (
        split != "dev"
        or offset < 0
        or offset + repeats > adapter.first_seed("train") - adapter.first_seed("dev")
    ):
        raise ValueError("offset must stay within development resets")
    train_tasks = tasks if train_tasks is None else train_tasks
    if sum(run is not None for run in (trained, offline_from, online_from)) > 1:
        raise ValueError(
            "Reuse the trained values, the offline value or the online one"
        )
    if (
        not 0 < repeats <= TRAIN_SEED_OFFSET
        or workers < 1
        or not tasks
        or not train_tasks
        or not set(tasks) | set(train_tasks) <= set(adapter.tasks)
    ):
        raise ValueError(
            f"Use positive repeats, workers and official tasks of {adapter.environment}"
        )
    train, validation = adapter.demonstrations("train"), adapter.demonstrations("val")
    completion, latent_executor, regions = load_regions(regions_run)
    if regions["train_sha256"] != train.fingerprint:
        raise ValueError("The scene-regions run used a different archive")
    executor_run = Path(regions["executor_run"])
    executor, _ = load_executor(executor_run)
    regions_sha = sha256((regions_run / WEIGHTS_FILE).read_bytes()).hexdigest()
    limit = adapter.action_limit
    source = trained or offline_from or online_from
    abstract_entry = earlier_abstraction(source, abstraction is not None)
    # The offline value does not depend on the executor; the online one does.
    executor_entry = earlier_region_executor(
        trained or online_from, region_executor is not None
    )
    if executor_entry is None and region_executor is not None and offline_from:
        executor_entry = json.loads((offline_from / "manifest.json").read_text()).get(
            "region_executor"
        )
    if region_executor is not None and abstraction is None:
        raise ValueError("A region executor pursues abstract goals: use --abstract")
    if realize is not None and (abstraction is None or region_executor is not None):
        raise ValueError(
            "Realize abstract subgoals: use --abstract, not a region executor"
        )
    realized = earlier_realizer(trained or online_from, realize is not None)
    if realized is None and realize is not None and offline_from:
        realized = json.loads((offline_from / "manifest.json").read_text()).get(
            "realizer"
        )
    if abstraction is not None and abstraction.source is not None and source:
        raise ValueError("A reused run keeps its own abstract world model")
    replaced = realize is not None or region_executor is not None
    out.mkdir(parents=True, exist_ok=False)
    full_completion, path_model, follower = completion, None, None
    if abstract_entry is not None:
        completion, path_model = load_abstraction(abstract_entry, completion)
    elif abstraction is not None and abstraction.source is not None:
        abstract_entry, completion, path_model = reused_abstraction(
            completion, abstraction
        )
    elif abstraction is not None:
        full = completion.config
        settings = dict(
            history=full.history, queries=full.queries, max_horizon=full.max_horizon
        )
        completion, path_model = fit_abstraction(
            completion,
            train.sample_windows(
                np.random.default_rng([full.seed, 800]), full.windows, **settings
            ),
            validation.sample_windows(np.random.default_rng(801), 512, **settings),
            train,
            adapter.success,
            limit,
            abstraction,
            out / "checkpoints",
            path=not replaced,
        )
        abstract_entry = save_abstraction(out, completion, path_model, abstraction)
    if abstraction is not None and path_model is None and not replaced:
        raise ValueError("The abstract world model has no path model to follow")
    if region_executor is not None:
        if executor_entry is None and region_executor.source is not None:
            executor_entry = region_entry(region_executor.source)
        if executor_entry is None:
            trained_executor = fit_region_executor(
                train,
                completion,
                replace(latent_executor.config, updates=region_executor.updates),
                adapter.success,
                seed=completion.config.seed,
                out=out / "checkpoints" / "region-executor",
            )
            executor_entry = save_region_executor(
                out,
                trained_executor,
                (adapter.observation_size, completion.config.latent_size, ACTION_SIZE),
                abstract_entry,
            )
        latent_executor = load_region_executor(executor_entry, abstract_entry)
        path_model = None
    if realize is not None:
        if realized is None and realize.source is not None:
            realized = realizer_entry(realize.source)
        if realized is None:
            realization, tracker = fit_realizer(
                train,
                completion,
                realize,
                seed=completion.config.seed,
                out=out / "checkpoints" / "realizer",
            )
            realized = save_realizer(
                out / "realizer", realization, tracker, realize, abstract_entry
            )
        follower = load_realizer(
            realized, abstract_entry, full_completion, realize.replan
        )
        if realize.route is not None:
            from worth_reaching.evaluation.route_executor import load_route_executor

            follower = replace(
                follower, route=load_route_executor(realize.route, abstract_entry)
            )
        path_model = None
    model = completion.config
    windows = validation.sample_windows(
        np.random.default_rng(801),
        512,
        history=model.history,
        queries=model.queries,
        max_horizon=model.max_horizon,
    )
    surprise = surprise_threshold(
        completion, windows, stream_seed(model.seed, 7200), config.surprise_quantile
    )
    if trained is None:
        latents = completion.encode_observations(train.observations)
        options = label_options(
            train,
            adapter.success,
            config.value.options,
            max_budget=limit,
            max_horizon=model.max_horizon,
            queries=model.queries,
            config=config.value,
            rng=np.random.default_rng([model.seed, 7100]),
        )
        start = None
        if online_from is not None:
            loaded = _load(online_from, regions_sha, model.latent_size, limit, config)[
                0
            ]
            offline, start = loaded[OFFLINE], loaded[ONLINE]
        elif offline_from is None:
            offline = fit_option_value(
                options,
                latents,
                limit,
                config.value,
                seed=model.seed,
                out=out / "checkpoints" / "value",
            )
        else:
            offline = _load(
                offline_from, regions_sha, model.latent_size, limit, config, (OFFLINE,)
            )[0][OFFLINE]
        collection = config.collection_arms(surprise)
        episodes = config.online.episodes
        train_base = adapter.first_seed("train")

        def collect(value, index):
            planned = [
                (arm, train_tasks[episode % len(train_tasks)], train_base + seed)
                for episode, seed in enumerate(
                    range(index * episodes, (index + 1) * episodes)
                )
                for arm in collection
            ]
            shards = _shards(planned, workers)
            with _pool(
                len(shards),
                completion,
                executor,
                latent_executor,
                {ONLINE: value},
                collection,
                adapter,
                config.online,
                path=path_model,
                realizer=follower,
            ) as pool:
                results = list(pool.map(partial(_play, collect=True), shards))
            return (
                [row for shard, _, _ in results for row in shard],
                [attempt for _, shard, _ in results for attempt in shard],
                [trial for _, _, shard in results for trial in shard],
            )

        online, rounds = shared.correct(
            collect,
            offline,
            options,
            latents,
            limit,
            config,
            seed=lambda index: stream_seed(model.seed, 7300, index),
            out=out,
            start=start,
        )
        values = {OFFLINE: offline.eval(), ONLINE: online}
        save_weights(
            out / OPTION_WEIGHTS,
            {name: weights(value) for name, value in values.items()},
        )
        weights_path = out / OPTION_WEIGHTS
        labels = {
            "labeled_options": int(len(options.first)),
            "labeled_goal_reached_share": float((options.first < NEVER).mean()),
            "offline_value_range": value_range(
                values[OFFLINE], options, latents, config.eval_costs[-1]
            ),
        }
    else:
        values, rounds, labels, recipe = _load(
            trained, regions_sha, model.latent_size, limit, config
        )
        weights_path = trained / OPTION_WEIGHTS
    if trained is None:
        recipe = config.recipe
    config = replace(config, planner=replace(config.planner, surprise=surprise))
    every = arms(config)
    arm_configs = shared.select_arms(every, arm_names)
    bank = None
    if any(
        not isinstance(setting, str) and setting.snap
        for _, setting in arm_configs.values()
    ):
        bank = shared.archive_bank(
            completion.encode_observations, train.observations, config.bank, model.seed
        )
    if trained is None:
        resets = {
            "tasks": list(train_tasks),
            "seeds": [
                adapter.first_seed("train"),
                adapter.first_seed("train")
                + config.online.rounds * config.online.episodes,
            ],
        }
    else:
        resets = json.loads((trained / "manifest.json").read_text())["training_resets"]
    if split == "train":
        starts = training_starts(
            resets["tasks"],
            recipe["online"],
            tasks,
            repeats,
            adapter.first_seed("train"),
        )
        seeds = sorted({seed for _, seed in starts})
    else:
        start_seed = adapter.first_seed(split) + offset
        seeds = list(range(start_seed, start_seed + repeats))
        starts = [(task, seed) for task in tasks for seed in seeds]
    write_json(
        out / "manifest.json",
        {
            "schema": SCHEMA,
            "environment": adapter.environment,
            "train_sha256": train.fingerprint,
            "versions": {
                name: version(name) for name in ("ogbench", "mujoco", "torch")
            },
            "regions_run": str(regions_run),
            "regions_weights_sha256": regions_sha,
            "executor_run": str(executor_run),
            "trained_run": str(trained) if trained else None,
            "offline_from": str(offline_from) if offline_from else None,
            "online_from": str(online_from) if online_from else None,
            "abstraction": abstract_entry,
            "region_executor": executor_entry,
            "realizer": None
            if realized is None
            else {
                **realized,
                "replan": realize.replan,
                "route": None if realize.route is None else str(realize.route),
            },
            "weights_sha256": sha256(weights_path.read_bytes()).hexdigest(),
            "recipe": recipe,
            "labels": labels,
            "rounds": rounds,
            "training_resets": resets,
            "planner": asdict(config.planner),
            "surprise_threshold": surprise,
            "bank": None if bank is None else len(bank),
            "evaluation": {
                "split": split,
                "tasks": list(tasks),
                "seeds": seeds,
                "starts": [list(start) for start in starts],
                "action_limit": limit,
            },
            "arms": {
                name: {
                    "value": value,
                    "planner": setting if isinstance(setting, str) else asdict(setting),
                }
                for name, (value, setting) in arm_configs.items()
            },
            "compute": {**describe(), "eval_workers": workers},
            "code_revision": code_revision(),
        },
    )
    planned = [(arm, task, seed) for task, seed in starts for arm in arm_configs]
    shards = _shards(planned, workers)
    with _pool(
        len(shards),
        completion,
        executor,
        latent_executor,
        values,
        every,
        adapter,
        bank=bank,
        path=path_model,
        realizer=follower,
    ) as pool:
        rows = [row for shard, *_ in pool.map(_play, shards) for row in shard]
    rows.sort(key=lambda row: (row["task"], row["arm"], row["seed"]))
    with gzip.open(out / "attempts.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    summary = {
        "labels": labels,
        "rounds": rounds,
        "surprise_threshold": surprise,
        "evaluation_environment_steps": sum(row["steps"] for row in rows),
        **shared.summarize(rows),
        "per_task": {
            str(task): shared.summarize([row for row in rows if row["task"] == task])
            for task in tasks
        },
    }
    write_json(out / "summary.json", summary)
    return summary
