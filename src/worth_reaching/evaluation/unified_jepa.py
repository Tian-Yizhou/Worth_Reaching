"""Offline training and matched development checks for a shared JEPA predictor."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from worth_reaching.adapters.base import TaskAdapter
from worth_reaching.data.artifacts import code_revision, write_json
from worth_reaching.data.play import Play
from worth_reaching.evaluation.paired import paired_stats
from worth_reaching.evaluation.ranking import execute_routes
from worth_reaching.evaluation.realization import TRACKER
from worth_reaching.evaluation.trajectory_jepa import _assets, frozen_encoder
from worth_reaching.models.realization import tracker_from_weights
from worth_reaching.models.route_executor import RouteExecutor
from worth_reaching.models.training import load_weights, stream_seed
from worth_reaching.models.trajectory_jepa import TrajectoryJEPA
from worth_reaching.models.unified_jepa import (
    UNROLL,
    UnifiedJEPA,
    WorldTable,
    fit,
    initialize,
)
from worth_reaching.planning.unified_jepa import imagine


def train(
    source: Path,
    out: Path,
    adapter: TaskAdapter,
    *,
    episodes: int,
    windows: int,
    updates: int,
    batch_size: int,
    seed: int,
) -> dict:
    started = monotonic()
    if min(episodes, windows, updates, batch_size) < 1 or seed < 0:
        raise ValueError("invalid training size or seed")
    torch.set_num_threads(2)
    base, sha, encoder, same = _assets(source, adapter)
    data = adapter.demonstrations("train")
    val = adapter.demonstrations("val")
    if data.fingerprint != base["train_sha256"]:
        raise ValueError("training archive differs from encoder source")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out.mkdir(exist_ok=False, parents=True)
    write_json(
        out / "manifest.json",
        dict(
            schema="unified_jepa_v1",
            environment=adapter.environment,
            source=str(source),
            world_models_sha256=sha,
            train=data.fingerprint,
            val=val.fingerprint,
            episodes=episodes,
            val_episodes=min(len(val.ends), episodes),
            windows=windows,
            updates=updates,
            batch_size=batch_size,
            seed=seed,
            unroll=UNROLL,
            device=device,
            limit=adapter.action_limit,
            code_revision=code_revision(),
        ),
    )
    play = Play.encode(data, encoder, same, episodes)
    held = Play.encode(val, encoder, same, min(len(val.ends), episodes))
    torch.manual_seed(seed)
    model = initialize(play, encoder.scale).to(device)

    def table(p, n, stream):
        rows = p.sample(
            n, adapter.action_limit, adapter.success, stream_seed(seed, stream)
        )
        return WorldTable(p, rows, model, encoder)

    metrics = fit(
        model,
        table(play, windows, 1),
        table(held, min(windows, 2048), 2),
        updates=updates,
        batch_size=batch_size,
        seed=stream_seed(seed, 3),
    )
    model.save(out / "unified.pt")
    UnifiedJEPA.load(out / "unified.pt")
    summary = dict(
        training_environment_steps=0, validation=metrics, seconds=monotonic() - started
    )
    write_json(out / "summary.json", summary)
    return summary


def _effects(pool, hits):
    """Cross the two proposal sources with both rankers at fixed candidate count."""
    n = pool["n"]
    effects = {"direct": float(hits[0])}
    for name, idx in (
        ("reference", np.arange(n)),
        ("unified", np.r_[0, n : 2 * n - 1]),
    ):
        effects[name + "_uniform"] = float(hits[idx].mean())
        for ranker in ("critic", "imagine"):
            scores = np.array(pool[ranker])[idx]
            best = idx[scores.argmax()]
            effects[name + "_" + ranker] = float(hits[best])
            effects[name + "_" + ranker + "_vs_direct"] = float(hits[best] - hits[0])
        effects[name + "_ranking_gain"] = (
            effects[name + "_imagine"] - effects[name + "_critic"]
        )
    effects["joint_vs_reference"] = (
        effects["unified_imagine"] - effects["reference_critic"]
    )
    # Equal length, different fills. Compare rankers only on discordant outcomes.
    delta = hits[n:] - hits[1:n]
    if delta.any():
        for ranker in ("critic", "imagine"):
            scores = np.array(pool[ranker])
            margin = (scores[n:] - scores[1:n]) * delta
            effects[ranker + "_same_length"] = float(
                (0.5 + 0.5 * np.sign(margin[delta != 0])).mean()
            )
    return effects


def evaluate(
    trained: Path,
    reference: Path,
    out: Path,
    adapter: TaskAdapter,
    *,
    tasks: tuple[int, ...],
    repeats: int,
    offset: int,
    samples: int,
    workers: int,
) -> dict:
    """Freeze predictions for both models and then execute every route on dev."""
    started = monotonic()
    if (
        min(samples, workers, repeats) < 1
        or not tasks
        or not set(tasks) <= set(adapter.tasks)
        or offset < 0
        or offset + repeats > adapter.first_seed("train") - adapter.first_seed("dev")
    ):
        raise ValueError("invalid development starts or evaluation sizes")
    torch.set_num_threads(1)
    entry, ref = [
        json.loads((p / "manifest.json").read_text()) for p in (trained, reference)
    ]
    source = Path(entry["source"])
    base, sha, encoder = frozen_encoder(source, adapter)
    if any(
        m["environment"] != adapter.environment
        or m["world_models_sha256"] != sha
        or m["limit"] != adapter.action_limit
        or Path(m["source"]).resolve() != source.resolve()
        for m in (entry, ref)
    ):
        raise ValueError(
            "incompatible encoder, controller source, environment or budget"
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UnifiedJEPA.load(trained / "unified.pt").to(device)
    baseline = TrajectoryJEPA.load(reference / "trajectory.pt")
    files = (
        source / "route/route-executor.pt",
        Path(base["realizer"]["run"]) / TRACKER,
    )
    executor = RouteExecutor.load(files[0])
    tracker = tracker_from_weights(load_weights(files[1]))
    hashes = {}
    for path in (trained / "unified.pt", reference / "trajectory.pt", *files):
        with path.open("rb") as f:
            hashes[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "manifest.json",
        dict(
            schema="unified_eval_v1",
            unified=entry,
            reference=ref,
            hashes=hashes,
            device=device,
            split="dev",
            offset=offset,
            repeats=repeats,
            tasks=list(tasks),
            samples=samples,
            workers=workers,
            versions={k: version(k) for k in ("ogbench", "mujoco", "torch")},
            code_revision=code_revision(),
        ),
    )
    paths = []
    jobs = []
    env = adapter.episodes()
    try:
        for task, start in adapter.starts("dev", repeats):
            if task not in tasks:
                continue
            start += offset
            obs, goal = env.reset(task, start)
            z, g = encoder.encode_observations(np.stack([obs, goal]))
            key = stream_seed(ref["seed"], task, start)
            plan = baseline.plan([], z, g, 1.0, seed=stream_seed(key, 0, 1), draws=1)
            new = model.propose([], z, g, 1.0)
            routes = plan.routes + new[1:]
            scores = np.r_[
                plan.scores,
                baseline.score([], z, g, 1.0, [r.intermediates for r in new[1:]]),
            ]
            pool = dict(
                task=task,
                seed=start,
                observation=obs.tolist(),
                goal=goal.tolist(),
                targets=[np.stack(r.targets).tolist() for r in routes],
                n=len(new),
                critic=scores.tolist(),
                screen=[],
                trials=[stream_seed(key, 0, 2)],
            )
            paths.append((pool, z, routes))
    finally:
        env.close()
    records = []
    for i in range(0, len(paths), 16):
        chunk = paths[i : i + 16]
        key = stream_seed(entry["seed"], offset, i, 91)
        predictions = imagine(
            model,
            encoder,
            executor,
            tracker,
            np.array([p["observation"] for p, _, _ in chunk], np.float32),
            np.stack([z for _, z, _ in chunk]),
            [r for _, _, r in chunk],
            steps=adapter.action_limit,
            samples=samples,
            seed=key,
        )
        for j, ((pool, _, routes), scores) in enumerate(
            zip(chunk, predictions, strict=True)
        ):
            path = out / f"task-{pool['task']}-{pool['seed']}" / "pool.json"
            path.parent.mkdir()
            pool.update(imagine=scores.tolist(), simulation_seed=key, batch_row=j)
            write_json(path, pool)
            jobs.extend((path, k) for k in range(len(routes)))
            records.append((path, pool))
    planning_seconds = monotonic() - started
    execute_routes(adapter, files, jobs, workers)
    rows = []
    steps = calls = 0
    for path, pool in records:
        trials = [
            json.loads((path.parent / f"route-{k}.json").read_text())["trials"][0]
            for k in range(len(pool["targets"]))
        ]
        steps += sum(t["steps"] for t in trials)
        calls += sum(t["keyframe_calls"] for t in trials)
        hits = np.array([int(t["success"]) for t in trials])
        row = dict(task=pool["task"], seed=pool["seed"], effects=_effects(pool, hits))
        write_json(path.parent / "paired.json", row)
        rows.append(row)

    def stats(batch):
        return paired_stats(batch, lambda r: r["effects"])

    result = dict(
        starts=len(rows),
        episodes=len(jobs),
        training_steps=0,
        steps=steps,
        keyframe_calls=calls,
        planning_seconds=planning_seconds,
        seconds=monotonic() - started,
        metrics=stats(rows),
        per_task={str(t): stats([r for r in rows if r["task"] == t]) for t in tasks},
    )
    write_json(out / "summary.json", result)
    return result
