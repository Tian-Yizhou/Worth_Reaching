"""Matched development trials of whole-state copying, transfer and completion."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from worth_reaching.adapters.base import TaskAdapter
from worth_reaching.data.artifacts import code_revision, write_json
from worth_reaching.evaluation.paired import paired_stats
from worth_reaching.evaluation.ranking import execute_routes
from worth_reaching.evaluation.realization import TRACKER
from worth_reaching.evaluation.trajectory_jepa import frozen_encoder
from worth_reaching.models.training import stream_seed
from worth_reaching.models.trajectory_jepa import TrajectoryJEPA
from worth_reaching.planning.transfer import ChangeBank


def _pool(bank, model, obs, goal, task, start, seed, trials):
    key = stream_seed(seed, task, start)
    proposals = bank.propose(model, [], obs, goal, 1.0, seed=stream_seed(key, 0, 1))
    routes = []
    arms = {}
    plans = {}
    for name, plan in proposals.plans.items():
        if not np.isfinite(plan.scores).all():
            raise ValueError("nonfinite route score")
        indices = []
        for route in plan.routes:
            targets = np.stack(route.targets).tolist()
            if targets not in routes:
                routes.append(targets)
            indices.append(routes.index(targets))
        plans[name] = dict(indices=indices, scores=plan.scores.tolist())
        arms[name] = indices[int(plan.scores.argmax())]
    arms["goal_only"] = 0
    # Compare exactly the same donor choices before any critic selection.
    pair = next(
        (i for i, sources in enumerate(proposals.sources) if len(sources) == 2), None
    )
    if pair is not None:
        for name in ("copy", "transfer"):
            arms[name + "_pair"] = plans[name]["indices"][pair]
    return dict(
        task=task,
        seed=start,
        observation=obs.tolist(),
        goal=goal.tolist(),
        plans=plans,
        sources=proposals.sources,
        arms=arms,
        targets=routes,
        n=len(routes),
        screen=[],
        trials=[
            stream_seed(key, 0, 2) if j == 0 else stream_seed(key, 0, 2, 2, j)
            for j in range(trials)
        ],
    )


def _effects(values):
    d = {
        k + "-goal_only": v - values["goal_only"]
        for k, v in values.items()
        if k != "goal_only"
    }
    for a, b in (
        ("transfer", "copy"),
        ("transfer", "completion"),
        ("hybrid", "transfer"),
        ("hybrid", "completion"),
        ("transfer_pair", "copy_pair"),
    ):
        if a in values and b in values:
            d[a + "-" + b] = values[a] - values[b]
    return d


def _report(paths):
    rows = []
    steps = episodes = 0
    for path in paths:
        pool = json.loads(path.read_text())
        hits = {}
        for i in set(pool["arms"].values()):
            trials = json.loads((path.parent / f"route-{i}.json").read_text())["trials"]
            if len(trials) != len(pool["trials"]):
                raise ValueError("incomplete controller trials")
            episodes += len(trials)
            steps += sum(r["steps"] for r in trials)
            hits[i] = float(np.mean([r["success"] for r in trials]))
        values = {arm: hits[i] for arm, i in pool["arms"].items()}
        rows.append(dict(task=pool["task"], seed=pool["seed"], success=values))
    return dict(
        episodes=episodes,
        steps=steps,
        rows=rows,
        success=paired_stats(rows, lambda r: r["success"]),
        paired=paired_stats(rows, lambda r: _effects(r["success"])),
    )


def run(
    trained: Path,
    out: Path,
    adapter: TaskAdapter,
    *,
    offset: int,
    repeats: int,
    trials: int,
    workers: int,
    readout: str,
) -> dict:
    """Freeze all alternatives before executing the selected fixed instructions."""
    if (
        min(repeats, trials, workers) < 1
        or offset < 0
        or offset + repeats > adapter.first_seed("train") - adapter.first_seed("dev")
    ):
        raise ValueError("invalid development range or evaluation size")
    started = monotonic()
    torch.set_num_threads(3)
    entry = json.loads((trained / "manifest.json").read_text())
    source = Path(entry["source"])
    base, sha, encoder = frozen_encoder(source, adapter)
    archive = adapter.demonstrations("train")
    if (
        entry["environment"] != adapter.environment
        or entry["limit"] != adapter.action_limit
        or entry["world_models_sha256"] != sha
        or archive.fingerprint != entry["train"]
        or archive.fingerprint != base["train_sha256"]
    ):
        raise ValueError("incompatible training data or encoder")
    checkpoint = trained / "trajectory.pt"
    model = TrajectoryJEPA.load(checkpoint)
    files = (
        source / "route/route-executor.pt",
        Path(base["realizer"]["run"]) / TRACKER,
    )
    points = source / "route/key-changes.npz"
    hashes = {}
    for path in (checkpoint, *files, points):
        with path.open("rb") as f:
            hashes[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    seed = entry["seed"]
    with np.load(points) as data:
        bank = ChangeBank(
            encoder,
            archive.observations,
            archive.ends,
            data["next_change"],
            adapter.action_limit,
            seed=stream_seed(seed, 33),
            readout=readout,
        )
    write_json(
        out / "manifest.json",
        dict(
            schema="change_transfer_v1",
            trained=str(trained),
            training_manifest=entry,
            hashes=hashes,
            train=archive.fingerprint,
            readout=readout,
            background_rows=bank.points[bank.panel].tolist(),
            segments=len(bank.start),
            split="dev",
            offset=offset,
            repeats=repeats,
            trials=trials,
            workers=workers,
            continuation="fixed_route",
            code_revision=code_revision(),
            versions={k: version(k) for k in ("ogbench", "torch", "mujoco")},
        ),
    )
    paths = []
    jobs = []
    env = adapter.episodes()
    try:
        for task, start in adapter.starts("dev", repeats):
            start += offset
            pool = _pool(
                bank, model, *env.reset(task, start), task, start, seed, trials
            )
            path = out / f"task-{task}-{start}" / "pool.json"
            path.parent.mkdir()
            write_json(path, pool)
            paths.append(path)
            jobs.extend((path, i) for i in sorted(set(pool["arms"].values())))
    finally:
        env.close()
    planning_seconds = monotonic() - started
    execute_routes(adapter, files, jobs, workers)
    result = _report(paths)
    result.update(
        planning_seconds=planning_seconds,
        seconds=monotonic() - started,
        training_environment_steps=0,
    )
    write_json(out / "summary.json", result)
    return result
