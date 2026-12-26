"""Does the frozen critic rank executable routes? Does the pool contain useful ones?"""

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
from worth_reaching.evaluation.paired import paired_stats
from worth_reaching.evaluation.realization import TRACKER
from worth_reaching.evaluation.trajectory_jepa import frozen_encoder
from worth_reaching.models.realization import tracker_from_weights
from worth_reaching.models.route_executor import POINTS, RouteExecutor
from worth_reaching.models.training import load_weights, stream_seed
from worth_reaching.models.trajectory_jepa import TrajectoryJEPA
from worth_reaching.planning.realization import RouteFollower

SCHEMA = "route_ranking_v1"


def _pool(model, encoder, obs, goal, task, start, seed, draws, screen, trials):
    """Freeze the policy pool and two out-of-pool controls before execution."""
    key = stream_seed(seed, task, start)
    z, g = (encoder.encode_observations(x[None])[0] for x in (obs, goal))
    args = ([], z, g, 1.0)
    plan = model.plan(*args, seed=stream_seed(key, 0, 1), draws=draws)
    routes = [r.intermediates for r in plan.routes]
    lengths = np.array(list(map(len, routes)))
    if lengths[0] != 0 or (lengths[1:] == 0).any() or not 2 <= lengths.max() < POINTS:
        raise ValueError(
            "expected direct first and all routes within executor capacity"
        )
    # The best route with at least two points always admits an order control.
    anchor = int(np.argmax(np.where(lengths >= 2, plan.scores, -np.inf)))
    fresh = model.plan(*args, seed=stream_seed(key, 0, 3), draws=1)
    other = next(
        r.intermediates for r in fresh.routes if len(r.intermediates) == lengths[anchor]
    )
    controls = [routes[anchor][::-1], other]
    scores = np.r_[plan.scores, model.score(*args, controls)]
    if not np.isfinite(scores).all():
        raise ValueError("non-finite candidate score")
    # Trial zero uses the standard direct-policy stream. Within a repeat every
    # route gets the same sequence of keyframe noise, independent of route index.
    return dict(
        task=task,
        seed=start,
        observation=obs.tolist(),
        goal=goal.tolist(),
        n=len(routes),
        anchor=anchor,
        scores=scores.tolist(),
        targets=[np.stack((*r, g)).tolist() for r in routes + controls],
        screen=[stream_seed(key, 0, 2, 1, i) for i in range(screen)],
        trials=[
            stream_seed(key, 0, 2) if i == 0 else stream_seed(key, 0, 2, 2, i)
            for i in range(trials)
        ],
        tie_seed=stream_seed(key, 0, 4),
    )


def _execute(env, pool, index, key, executor, tracker, limit):
    obs, goal = env.reset(pool["task"], pool["seed"])
    if not np.array_equal(obs, pool["observation"]) or not np.array_equal(
        goal, pool["goal"]
    ):
        raise ValueError("development reset mismatch")
    targets = np.asarray(pool["targets"][index], np.float32)
    policy = RouteFollower(executor, tracker, targets, key)
    for step in range(1, limit + 1):
        obs, hit, done = env.step(policy(obs))
        if hit or done:
            break
    return dict(
        success=bool(hit),
        steps=step,
        keyframe_calls=policy.plan_calls,
        termination="success" if hit else "done" if done else "limit",
    )


def _shard(adapter, files, jobs):
    torch.set_num_threads(1)
    executor = RouteExecutor.load(files[0])
    tracker = tracker_from_weights(load_weights(files[1]))
    env = adapter.episodes()
    try:
        for path, index in jobs:
            pool = json.loads(path.read_text())
            result = {}
            for phase in ("screen", "trials"):
                if phase == "screen" and index >= pool["n"]:
                    continue
                result[phase] = [
                    _execute(
                        env, pool, index, key, executor, tracker, adapter.action_limit
                    )
                    for key in pool[phase]
                ]
            write_json(path.parent / f"route-{index}.json", result)
    finally:
        env.close()


def execute_routes(
    adapter: TaskAdapter,
    files: tuple[Path, Path],
    jobs: list[tuple[Path, int]],
    workers: int,
) -> None:
    """Run fixed instructions under paired controller streams."""
    workers = min(workers, len(jobs))
    if workers == 1:
        _shard(adapter, files, jobs)
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            futures = [
                pool.submit(_shard, adapter, files, jobs[i::workers])
                for i in range(workers)
            ]
            for future in futures:
                future.result()


def _choose(screen, seed):
    """Prefer direct on a tie, otherwise break ties independently of score and order."""
    winners = np.flatnonzero(screen == np.max(screen))
    return 0 if 0 in winners else int(np.random.default_rng(seed).choice(winners))


def _measure(pool, records):
    n = pool["n"]
    scores = np.array(pool["scores"])
    top = int(scores[:n].argmax())
    anchor = pool["anchor"]
    if set(pool["screen"]) & set(pool["trials"]):
        raise ValueError("screening and trial streams overlap")
    if len(records) != n + 2:
        raise ValueError("incomplete candidate pool")

    def outcomes(phase, rows):
        if any(len(r[phase]) != len(pool[phase]) for r in rows):
            raise ValueError("incomplete paired evaluation")
        return np.array([[int(t["success"]) for t in r[phase]] for r in rows])

    screen = outcomes("screen", records[:n]).mean(1)
    pick = _choose(screen, pool["tie_seed"])
    trials = outcomes("trials", records)
    rates = trials.mean(1)
    direct, ranked, selected = rates[[0, top, pick]]
    uniform = rates[:n].mean()
    effects = dict(
        direct=direct,
        top=ranked,
        uniform=uniform,
        selected=selected,
        top_vs_direct=ranked - direct,
        top_vs_uniform=ranked - uniform,
        selected_vs_direct=selected - direct,
        selected_vs_top=selected - ranked,
        top_nonempty=float(top != 0),
        selected_nonempty=float(pick != 0),
        anchor_vs_reversed=rates[anchor] - rates[n],
        anchor_vs_resampled=rates[anchor] - rates[n + 1],
        score_vs_reversed=scores[anchor] - scores[n],
        score_vs_resampled=scores[anchor] - scores[n + 1],
    )
    # Compare successful and unsuccessful routes within each execution stream.
    # A homogeneous trial has no informative pair. Weight eligible starts equally.
    agreements = []
    for y in trials[:n].T:
        if y.min() != y.max():
            diff = scores[:n][y == 1, None] - scores[:n][y == 0]
            agreements.append(((diff > 0) + 0.5 * (diff == 0)).mean())
    if agreements:
        effects["pair_accuracy"] = np.mean(agreements)
    return dict(
        task=pool["task"],
        seed=pool["seed"],
        top=top,
        selected=pick,
        screening_rates=screen.tolist(),
        trial_rates=rates.tolist(),
        effects={k: float(v) for k, v in effects.items()},
    )


def _report(paths):
    counts = {}
    rows = []
    for path in paths:
        pool = json.loads(path.read_text())
        records = [
            json.loads((path.parent / f"route-{i}.json").read_text())
            for i in range(pool["n"] + 2)
        ]
        row = _measure(pool, records)
        write_json(path.parent / "paired.json", row)
        rows.append(row)
        for i, record in enumerate(records):
            for phase, outcomes in record.items():
                group = phase if i < pool["n"] else "controls"
                c = counts.setdefault(
                    group, dict(episodes=0, steps=0, keyframe_calls=0)
                )
                c["episodes"] += len(outcomes)
                for key in ("steps", "keyframe_calls"):
                    c[key] += sum(t[key] for t in outcomes)

    def stats(group):
        return paired_stats(group, lambda r: r["effects"])

    return dict(
        schema=SCHEMA,
        starts=len(rows),
        training_steps=0,
        evaluation=counts,
        metrics=stats(rows),
        per_task={
            str(t): stats([r for r in rows if r["task"] == t])
            for t in sorted({r["task"] for r in rows})
        },
    )


def run(
    trained: Path,
    out: Path,
    adapter: TaskAdapter,
    *,
    tasks: tuple[int, ...],
    offset: int,
    repeats: int,
    draws: int,
    screen: int,
    trials: int,
    workers: int,
) -> dict:
    """Evaluate fixed instructions with no high-level switches on development only."""
    started = monotonic()
    if (
        not tasks
        or not set(tasks) <= set(adapter.tasks)
        or min(repeats, draws, screen, trials, workers) < 1
        or offset < 0
        or offset + repeats > adapter.first_seed("train") - adapter.first_seed("dev")
    ):
        raise ValueError("invalid development starts or experiment sizes")
    torch.set_num_threads(1)
    entry = json.loads((trained / "manifest.json").read_text())
    source = Path(entry["source"])
    base, sha, encoder = frozen_encoder(source, adapter)
    if (
        entry["environment"] != adapter.environment
        or entry["limit"] != adapter.action_limit
        or entry["world_models_sha256"] != sha
    ):
        raise ValueError("trajectory checkpoint mismatch")
    checkpoint = trained / "trajectory.pt"
    model = TrajectoryJEPA.load(checkpoint)
    files = (
        source / "route/route-executor.pt",
        Path(base["realizer"]["run"]) / TRACKER,
    )
    hashes = {}
    for file in (checkpoint, *files):
        with file.open("rb") as f:
            hashes[str(file)] = hashlib.file_digest(f, "sha256").hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "manifest.json",
        dict(
            schema=SCHEMA,
            trained=str(trained),
            training_manifest=entry,
            hashes=hashes,
            environment=adapter.environment,
            limit=adapter.action_limit,
            split="dev",
            tasks=list(tasks),
            offset=offset,
            repeats=repeats,
            draws=draws,
            screen=screen,
            trials=trials,
            workers=workers,
            continuation="fixed_route",
            versions={k: version(k) for k in ("ogbench", "mujoco", "torch")},
            code_revision=code_revision(),
        ),
    )
    paths, jobs = [], []
    env = adapter.episodes()
    try:
        for task, start in adapter.starts("dev", repeats):
            if task not in tasks:
                continue
            start += offset
            path = out / f"task-{task}-{start}" / "pool.json"
            path.parent.mkdir()
            pool = _pool(
                model,
                encoder,
                *env.reset(task, start),
                task,
                start,
                entry["seed"],
                draws,
                screen,
                trials,
            )
            write_json(path, pool)
            paths.append(path)
            jobs.extend((path, i) for i in range(pool["n"] + 2))
    finally:
        env.close()
    execute_routes(adapter, files, jobs, workers)
    result = _report(paths)
    result["seconds"] = monotonic() - started
    write_json(out / "summary.json", result)
    return result
