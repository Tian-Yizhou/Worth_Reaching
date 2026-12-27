"""Train from play, then compare completed routes with goal-only execution."""

import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from worth_reaching.adapters.base import TaskAdapter
from worth_reaching.data.artifacts import code_revision, write_json
from worth_reaching.data.play import Play
from worth_reaching.evaluation.abstraction import (
    load_abstract_encoder,
    world_models_sha,
)
from worth_reaching.evaluation.realization import TRACKER
from worth_reaching.models.continuous_completion import FrozenEncoder
from worth_reaching.models.realization import tracker_from_weights
from worth_reaching.models.route_executor import RouteExecutor
from worth_reaching.models.same import Same
from worth_reaching.models.sparse_completion import DRAWS, prepare_targets
from worth_reaching.models.training import load_weights, stream_seed
from worth_reaching.models.trajectory_jepa import Table, TrajectoryJEPA, fit
from worth_reaching.planning.trajectory_jepa import TrajectoryPolicy


def frozen_encoder(
    source: Path, adapter: TaskAdapter
) -> tuple[dict, str, FrozenEncoder]:
    """Validate shared source manifests and load only the observation codec."""
    base = json.loads((source / "offline/manifest.json").read_text())
    route = json.loads((source / "route/manifest.json").read_text())
    if adapter.environment != base["environment"] or route["task"] != adapter.name:
        raise ValueError("source environment mismatch")
    sha = world_models_sha(base["abstraction"])
    if (
        sha != route["world_models_sha256"]
        or sha != base["realizer"]["world_models_sha256"]
    ):
        raise ValueError("different abstract encoders")
    encoder = load_abstract_encoder(base["abstraction"])
    return base, sha, encoder


def _assets(source, adapter):
    base, sha, encoder = frozen_encoder(source, adapter)
    same = Same.load(source / "route/same.pt", encoder.config.latent_size)
    with np.load(source / "route/key-changes.npz") as changes:
        same.rest = tuple(changes["rest"])
    return base, sha, encoder, same


def _evaluate(
    adapter,
    source,
    base,
    encoder,
    same,
    model,
    seed,
    tasks,
    repeats,
    draws,
    out,
    offset,
):
    executor = RouteExecutor.load(source / "route/route-executor.pt")
    tracker = tracker_from_weights(
        load_weights(Path(base["realizer"]["run"]) / TRACKER)
    )

    def encode(x):
        return encoder.encode_observations(np.asarray(x, np.float32)[None])[0]

    env = adapter.episodes()
    rows = []
    try:
        for task, start in adapter.starts("dev", repeats):
            if task not in tasks:
                continue
            start += offset
            row = dict(task=task, seed=start)
            for arm in ("direct", "planned"):
                obs, goal = env.reset(task, start)
                if arm == "direct":
                    initial = (obs.copy(), goal.copy())
                elif not (
                    np.array_equal(initial[0], obs) and np.array_equal(initial[1], goal)
                ):
                    raise ValueError("development reset mismatch")
                agent = TrajectoryPolicy(
                    model,
                    encode,
                    same,
                    executor,
                    tracker,
                    adapter.action_limit,
                    stream_seed(seed, task, start),
                    direct=arm == "direct",
                    draws=draws,
                )
                for step in range(1, adapter.action_limit + 1):
                    obs, hit, done = env.step(agent(obs, goal))
                    if hit or done:
                        break
                row[arm] = dict(
                    success=bool(hit), steps=step, decisions=agent.decisions
                )
            rows.append(row)
            write_json(out / f"task-{task}-{start}.json", row)
    finally:
        env.close()
    return {
        arm: dict(
            success=float(np.mean([r[arm]["success"] for r in rows])),
            steps=sum(r[arm]["steps"] for r in rows),
        )
        for arm in ("direct", "planned")
    }


def run(
    source: Path,
    out: Path,
    adapter: TaskAdapter,
    *,
    episodes: int,
    windows: int,
    updates: int,
    batch_size: int,
    seed: int,
    guided: bool,
    draws: int,
    repeats: int,
    tasks: tuple[int, ...],
    reuse: Path | None = None,
    offset: int = 0,
    change_targets: str | None = None,
) -> dict:
    started = monotonic()
    if (
        min(episodes, updates, windows, batch_size, draws) < 1
        or min(repeats, offset) < 0
        or repeats + offset > adapter.first_seed("train") - adapter.first_seed("dev")
    ):
        raise ValueError("invalid training size or development repeats")
    if change_targets is not None and (
        change_targets not in ("predictive", "random", "full")
        or guided
        or reuse is not None
    ):
        raise ValueError("change targets require a fresh run without value guidance")
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a fresh output directory")
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    base, sha, encoder, same = _assets(source, adapter)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    entry = dict(
        schema="trajectory_jepa_v1",
        environment=adapter.environment,
        source=str(source),
        world_models_sha256=sha,
        episodes=episodes,
        windows=windows,
        updates=updates,
        batch_size=batch_size,
        seed=seed,
        guided=guided,
        draws=draws,
        repeats=repeats,
        tasks=list(tasks),
        split="dev",
        offset=offset,
        limit=adapter.action_limit,
        device=device,
        code_revision=code_revision(),
    )
    result = {"training_environment_steps": 0}
    if reuse is None:
        train = adapter.demonstrations("train")
        val = adapter.demonstrations("val")
        if train.fingerprint != base["train_sha256"]:
            raise ValueError("training archive differs from encoder source")
        entry.update(
            train=train.fingerprint, val=val.fingerprint, initialization_seed=seed
        )
        if change_targets:
            entry["selection"] = dict(
                mode=change_targets,
                draws=DRAWS,
                updates=updates,
                seed=stream_seed(seed, 4),
            )
        write_json(out / "manifest.json", entry)
        play = Play.encode(train, encoder, same, episodes)
        held = Play.encode(val, encoder, same, min(len(val.ends), episodes))
        # Loading frozen assets must not change planner initialization.
        torch.manual_seed(seed)
        model = TrajectoryJEPA(play.z.mean(0), play.z.std(0), adapter.action_size).to(
            device
        )

        def table(data, size, stream):
            rows = data.sample(
                size, adapter.action_limit, adapter.success, stream_seed(seed, stream)
            )
            return Table(data, rows, model)

        training = table(play, windows, 1)
        validation = table(held, min(2048, windows), 2)
        if change_targets:
            result["selection"] = prepare_targets(
                model,
                training,
                validation,
                mode=change_targets,
                updates=updates,
                batch_size=batch_size,
                seed=entry["selection"]["seed"],
                out=out,
            )
        result["offline"] = fit(
            model,
            training,
            validation,
            updates=updates,
            batch_size=batch_size,
            seed=stream_seed(seed, 3),
            guided=guided,
        )
        model.save(out / "trajectory.pt")
        model = TrajectoryJEPA.load(out / "trajectory.pt")
    else:
        previous = json.loads((reuse / "manifest.json").read_text())
        if (
            previous["world_models_sha256"] != sha
            or previous["environment"] != adapter.environment
        ):
            raise ValueError("incompatible trajectory checkpoint")
        model = TrajectoryJEPA.load(reuse / "trajectory.pt")
        for name in ("episodes", "windows", "updates", "batch_size", "guided"):
            entry[name] = previous[name]
        entry.update(reuse=str(reuse), training_manifest=previous)
        write_json(out / "manifest.json", entry)
    if repeats:
        result["development"] = _evaluate(
            adapter,
            source,
            base,
            encoder,
            same,
            model,
            seed,
            tasks,
            repeats,
            draws,
            out,
            offset,
        )
    result["seconds"] = monotonic() - started
    write_json(out / "summary.json", result)
    return result
