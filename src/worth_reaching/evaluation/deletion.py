"""Matched first-instruction interventions with frozen key-chain checkpoints."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from worth_reaching.adapters.base import TaskAdapter
from worth_reaching.data.artifacts import code_revision, write_json
from worth_reaching.evaluation.abstraction import load_abstraction, world_models_sha
from worth_reaching.evaluation.realization import TRACKER, load_realizer
from worth_reaching.evaluation.scene_options import load_regions
from worth_reaching.models.key_chain import KeyChainModels
from worth_reaching.models.route_executor import POINTS, RouteExecutor
from worth_reaching.models.same import Same
from worth_reaching.models.training import stream_seed
from worth_reaching.planning.key_chain import KeyChainPlanner

SCHEMA = "route_deletion_v1"


def _load(source, adapter):
    entry = json.loads((source / "manifest.json").read_text())
    if (
        entry["environment"] != adapter.environment
        or entry["evaluation"]["action_limit"] != adapter.action_limit
    ):
        raise ValueError("source environment or budget mismatch")
    trained = Path(entry["trained_run"])
    route = Path(entry["route_run"])
    base = json.loads((trained / "manifest.json").read_text())
    sha = world_models_sha(base["abstraction"])
    if (
        sha != entry["world_models_sha256"]
        or sha
        != json.loads((route / "manifest.json").read_text())["world_models_sha256"]
    ):
        raise ValueError("mismatched abstract encoders")
    full, _, _ = load_regions(Path(base["regions_run"]))
    abstract, _ = load_abstraction(base["abstraction"], full)
    models = KeyChainModels.load(Path(entry["models"]))
    same = Same.load(route / "same.pt", len(models.mean))
    with np.load(route / "key-changes.npz") as changes:
        same.rest = tuple(changes["rest"])
    tracker = load_realizer(
        base["realizer"], base["abstraction"], full, entry["replan"]
    ).tracker
    files = [
        Path(entry["models"]),
        Path(entry["executor"]),
        route / "same.pt",
        route / "key-changes.npz",
        Path(base["realizer"]["run"]) / TRACKER,
        Path(base["abstraction"]["run"]) / base["abstraction"]["weights"],
    ]
    hashes = {}
    for path in files:
        with path.open("rb") as data:
            hashes[str(path)] = hashlib.file_digest(data, "sha256").hexdigest()
    return (
        (abstract, models, same, RouteExecutor.load(Path(entry["executor"])), tracker),
        entry,
        hashes,
    )


def _spans(n, all_spans):
    # The direct arm already removes the whole route, including a singleton.
    for length in range(1, n if all_spans else min(2, n)):
        for start in range(n - length + 1):
            yield start, start + length


def _rollout(env, task, seed, start, goal, policy, budget):
    obs, target = env.reset(task, seed)
    if not (np.array_equal(obs, start) and np.array_equal(goal, target)):
        raise ValueError("seeded reset did not reproduce observation and goal")
    trace = hashlib.sha256()
    calls = 0
    for step in range(1, budget + 1):
        old = policy.follower
        action = policy(obs, target)
        if old is not None and old is not policy.follower:
            calls += old.plan_calls
        trace.update(action.tobytes())
        obs, success, done = env.step(action)
        trace.update(obs.tobytes())
        if success or done:
            break
    decisions = policy.log.decisions
    return dict(
        success=bool(success),
        steps=step,
        first_success=step if success else None,
        termination="success" if success else "limit" if step == budget else "done",
        trace=trace.hexdigest(),
        switches=len(decisions) - 1,
        decisions=decisions,
        planner_calls=sum(not d.get("supplied", False) for d in decisions),
        route_calls=calls + policy.follower.plan_calls,
        tracker_calls=step,
    )


def _pair(env, task, seed, make, budget, key, out, all_spans):
    obs, goal = (a.copy() for a in env.reset(task, seed))
    original = make(None)
    route = original.propose_first(obs, goal)
    points = route.intermediates
    n = len(points)
    row = dict(
        schema=SCHEMA,
        task=task,
        seed=seed,
        budget=budget,
        stream=key,
        observation=obs.tolist(),
        goal=goal.tolist(),
        targets=np.stack(route.targets).tolist(),
        proposal=original.log.decisions[0],
        n=n,
        arms={},
    )
    path = out / f"task-{task}-{seed}.json"
    if n + 1 > POINTS:
        row["excluded"] = "executor_capacity"
        write_json(path, row)
        return row
    variants = {"full": points, "replay": None, "direct": ()}
    spans = {"direct": [0, n]}
    for a, b in _spans(n, all_spans):
        label = f"drop-{a}-{b}"
        spans[label] = [a, b]
        variants[label] = route.without(a, b).intermediates
    row["spans"] = spans
    if n:
        states = np.stack([original.history[0], *points])
        p = original.models.reach_probability(
            states, np.broadcast_to(route.goal, states.shape).copy()
        )
        row["reach_gain"] = np.diff(p).tolist()
        candidates = [list(points)] + [
            list(points[:i] + points[i + 1 :]) for i in range(n)
        ]
        v = original.models.score(
            original.history, states[0], route.goal, candidates, 1.0
        )
        row["value_loss"] = (v[0] - v[1:]).tolist()
    write_json(path, row)
    for name, instruction in variants.items():
        result = _rollout(env, task, seed, obs, goal, make(instruction), budget)
        row["arms"][name] = result
        write_json(path, row)
        if name == "replay" and any(
            result[k] != row["arms"]["full"][k]
            for k in ("trace", "steps", "success", "termination")
        ):
            raise ValueError(f"unmodified replay diverged for task {task}, seed {seed}")
    return row


def _batch(payload):
    adapter, bundle, entry, starts, out, all_spans = payload
    torch.set_num_threads(1)
    abstract, models, same, executor, tracker = bundle

    def encode(x):
        return abstract.encode_observations(np.asarray(x, np.float32)[None])[0]

    env = adapter.episodes()
    rows = []
    try:
        for task, seed in starts:
            key = stream_seed(int(abstract.config.seed), task, seed)

            def make(points, key=key):
                return KeyChainPlanner(
                    models,
                    encode,
                    same,
                    executor,
                    tracker,
                    key,
                    adapter.action_limit,
                    initial_points=points,
                    samples=entry["samples"],
                    replan=entry["replan"],
                )

            rows.append(
                _pair(env, task, seed, make, adapter.action_limit, key, out, all_spans)
            )
    finally:
        env.close()
    return rows


def run(
    source: Path,
    out: Path,
    adapter: TaskAdapter,
    *,
    repeats: int,
    workers: int,
    tasks: tuple[int, ...],
    all_spans: bool = False,
) -> dict:
    started = monotonic()
    if (
        not 1 <= repeats <= adapter.first_seed("train") - adapter.first_seed("dev")
        or workers < 1
        or not tasks
    ):
        raise ValueError(
            "expected positive workers, tasks and repeats within development split"
        )
    starts = [
        (task, seed) for task, seed in adapter.starts("dev", repeats) if task in tasks
    ]
    if {t for t, _ in starts} != set(tasks):
        raise ValueError("requested task has no development starts")
    torch.set_num_threads(1)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    bundle, entry, hashes = _load(source, adapter)
    workers = min(len(starts), workers)
    write_json(
        out / "manifest.json",
        dict(
            schema=SCHEMA,
            source=str(source),
            checkpoint_sha256=hashes,
            source_manifest=entry,
            split="dev",
            executor_capacity=POINTS,
            versions={
                pkg: version(pkg) for pkg in ("torch", "ogbench", "mujoco", "numpy")
            },
            device="cpu",
            starts=starts,
            all_spans=all_spans,
            workers=workers,
            training_seed=int(bundle[0].config.seed),
            code_revision=code_revision(),
        ),
    )
    jobs = [
        (adapter, bundle, entry, starts[i::workers], out, all_spans)
        for i in range(workers)
    ]
    if workers == 1:
        rows = _batch(jobs[0])
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            rows = [r for batch in pool.map(_batch, jobs) for r in batch]
    rows.sort(key=lambda r: (r["task"], r["seed"]))
    summary = summarize(rows)
    summary["seconds"] = monotonic() - started
    write_json(out / "summary.json", summary)
    return summary


def _effects(row: dict) -> dict[str, float]:
    arms = row["arms"]
    full = int(arms["full"]["success"])
    direct = int(arms["direct"]["success"])
    scores = {"full": full, "direct": direct, "full_minus_direct": full - direct}
    n = row["n"]
    for width in range(2, n):
        labels = [f"drop-{i}-{i + width}" for i in range(n - width + 1)]
        if labels[0] in arms:
            scores[f"span_{width}_loss"] = full - float(
                np.mean([arms[k]["success"] for k in labels])
            )
    if n == 0:
        return scores
    losses = np.array(
        [
            full - int(arms[name]["success"])
            for name in (
                ["direct"] if n == 1 else [f"drop-{i}-{i + 1}" for i in range(n)]
            )
        ]
    )
    scores["uniform_loss"] = float(losses.mean())
    if n >= 2:
        # Compare rankings within each start. Split ties uniformly before aggregation.
        scores["ranking_uniform_loss"] = float(losses.mean())
        for name, values in {
            "reach_gain": row["reach_gain"],
            "value_loss": row["value_loss"],
            "first": -np.arange(n),
            "last": np.arange(n),
        }.items():
            best = np.asarray(values) == np.max(values)
            scores[name + "_vs_uniform"] = float(losses[best].mean() - losses.mean())
    return scores


def _stats(rows: list[dict]) -> dict:
    # Bootstrap whole matched starts within tasks, averaging eligible tasks equally.
    rng = np.random.default_rng(7019)
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(_effects(row))
    result = {}
    for name in sorted({k for group in by_task.values() for d in group for k in d}):
        groups = [
            np.array([d[name] for d in group if name in d])
            for group in by_task.values()
        ]
        groups = [g for g in groups if g.size]
        count = sum(g.size for g in groups)
        mean = float(np.mean([g.mean() for g in groups]))
        interval = None
        if min(g.size for g in groups) > 1:
            means = [rng.choice(g, (2000, len(g))).mean(1) for g in groups]
            interval = np.quantile(np.mean(means, axis=0), [0.025, 0.975]).tolist()
        result[name] = dict(mean=mean, starts=count, tasks=len(groups), ci95=interval)
    return result


def summarize(rows: list[dict]) -> dict:
    """Aggregate only complete pairs. An absent task never silently becomes zero."""
    active = [r for r in rows if "excluded" not in r]
    counts = {}
    for r in active:
        full, replay = r["arms"]["full"], r["arms"]["replay"]
        if any(
            full[k] != replay[k] for k in ("success", "steps", "termination", "trace")
        ):
            raise ValueError("unmodified replay diverged")
        for arm, trial in r["arms"].items():
            name = "deletion" if arm.startswith("drop-") else arm
            c = counts.setdefault(name, dict(episodes=0, steps=0))
            c["episodes"] += 1
            c["steps"] += trial["steps"]
    return dict(
        schema=SCHEMA,
        starts=len(rows),
        capacity_exclusions=[[r["task"], r["seed"]] for r in rows if "excluded" in r],
        training_steps=0,
        excluded=len(rows) - len(active),
        empty=sum(r["n"] == 0 for r in active),
        singleton=sum(r["n"] == 1 for r in active),
        replays_verified=len(active),
        steps=sum(c["steps"] for c in counts.values()),
        evaluation=counts,
        metrics=_stats(active),
        per_task={
            str(task): _stats([r for r in active if r["task"] == task])
            for task in sorted({r["task"] for r in rows})
        },
    )
