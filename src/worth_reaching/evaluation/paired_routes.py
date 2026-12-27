"""Train the JEPA route critic on paired terminal outcomes, then freeze it for dev."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from worth_reaching.adapters.base import TaskAdapter
from worth_reaching.data.artifacts import code_revision, write_json
from worth_reaching.data.play import history_rows
from worth_reaching.evaluation.paired import paired_stats
from worth_reaching.evaluation.ranking import execute_routes
from worth_reaching.evaluation.realization import TRACKER
from worth_reaching.evaluation.trajectory_jepa import frozen_encoder
from worth_reaching.models.paired_routes import alternatives, fit_outcomes
from worth_reaching.models.realization import tracker_from_weights
from worth_reaching.models.route_executor import RouteExecutor
from worth_reaching.models.training import load_weights, stream_seed
from worth_reaching.models.trajectory_jepa import TrajectoryJEPA
from worth_reaching.planning.realization import RouteFollower


def _read(path):
    return json.loads(path.read_text())


def _collect(adapter, trained, files, jobs):
    """One shared public history per reset. Replay actions without restoring state."""
    torch.set_num_threads(1)
    entry = _read(trained / "manifest.json")
    _, _, enc = frozen_encoder(Path(entry["source"]), adapter)
    model = TrajectoryJEPA.load(trained / "trajectory.pt")
    executor = RouteExecutor.load(files[0])
    tracker = tracker_from_weights(load_weights(files[1]))
    limit = adapter.action_limit
    env = adapter.episodes()
    try:
        for path, task, start, later in jobs:
            key = stream_seed(entry["seed"], 610, task, start)
            obs, goal = env.reset(task, start)
            zgoal = enc.encode_observations(goal[None])[0]
            prefix = RouteFollower(executor, tracker, [zgoal], stream_seed(key, 1))
            cut = (
                int(np.random.default_rng(key).integers(1, limit // 2 + 1))
                if later
                else 0
            )
            states, actions = [], []
            hit = done = False
            for _ in range(cut):
                states.append(obs.copy())
                act = prefix(obs)
                actions.append(act.copy())
                obs, hit, done = env.step(act)
                if hit or done:
                    break
            row = dict(
                split="train",
                task=task,
                seed=start,
                prefix_steps=len(actions),
                prefix_calls=prefix.plan_calls,
            )
            if hit or done:
                write_json(
                    path,
                    dict(
                        **row,
                        early_success=bool(hit),
                        episodes=1,
                        steps=len(actions),
                        calls=prefix.plan_calls,
                    ),
                )
                continue
            ix = history_rows(np.array([0]), np.array([cut]))[0]
            past = [i for i in ix if i >= 0]
            z = enc.encode_observations(np.stack([*[states[i] for i in past], obs]))
            history = [
                (x.tolist(), actions[i].tolist())
                for x, i in zip(z[:-1], past, strict=True)
            ]
            remaining = (limit - cut) / limit
            batch = alternatives(
                model, history, z[-1], zgoal, remaining, seed=stream_seed(key, 2)
            )
            trial = stream_seed(key, 3)
            row.update(
                history=history,
                current=z[-1].tolist(),
                remaining=remaining,
                targets=[np.stack(r.targets).tolist() for r in batch.routes],
                gap=batch.gap,
                trial=trial,
            )
            # Only pre-decision public context enters the scorer.
            runs = []
            branch = obs.copy()
            for j, r in enumerate(batch.routes):
                if j:
                    obs, g = env.reset(task, start)
                    if not np.array_equal(g, goal):
                        raise ValueError("training goal mismatch")
                    for state, act in zip(states, actions, strict=True):
                        if not np.array_equal(obs, state):
                            raise ValueError("training history mismatch")
                        obs, hit, done = env.step(act)
                        if hit or done:
                            raise ValueError("early termination during prefix replay")
                    if not np.array_equal(obs, branch):
                        raise ValueError("training branch mismatch")
                policy = RouteFollower(executor, tracker, r.targets, trial)
                for step in range(cut + 1, limit + 1):
                    obs, hit, done = env.step(policy(obs))
                    if hit or done:
                        break
                runs.append(
                    dict(success=bool(hit), steps=step, calls=policy.plan_calls)
                )
            write_json(
                path,
                dict(
                    **row,
                    runs=runs,
                    outcomes=[int(t["success"]) for t in runs],
                    episodes=len(runs),
                    steps=sum(t["steps"] for t in runs),
                    calls=prefix.plan_calls + sum(t["calls"] for t in runs),
                ),
            )
    finally:
        env.close()


def _pool(models, encoder, obs, goal, task, start, seed, trials):
    key = stream_seed(seed, 611, task, start)
    current, target = encoder.encode_observations(np.stack([obs, goal]))
    args = ([], current, target, 1.0)
    prior = models["play"]
    proposal_seed = stream_seed(key, 2)
    edit = alternatives(prior, *args, seed=proposal_seed)
    routes = edit.candidates
    choices = {"direct": 0, "original": int(edit.original.scores.argmax())}
    scores = {}
    for name, model in models.items():
        values = model.score(*args, [r.intermediates for r in routes])
        if not np.isfinite(values).all():
            raise ValueError("nonfinite value")
        scores[name] = values.tolist()
        choices[name] = int(values.argmax())
    return dict(
        task=task,
        seed=start,
        observation=obs.tolist(),
        goal=goal.tolist(),
        targets=[np.stack(r.targets).tolist() for r in routes],
        n=len(routes),
        choices=choices,
        scores=scores,
        gap=edit.gap,
        edited_length=len(edit.routes[1].intermediates),
        screen=[],
        trials=[stream_seed(key, 3, j) for j in range(trials)],
    )


def _report(paths):
    rows = []
    steps = episodes = calls = 0
    for path in paths:
        p = _read(path)
        rates = {}
        for idx in set(p["choices"].values()):
            runs = _read(path.parent / f"route-{idx}.json")["trials"]
            if len(runs) != len(p["trials"]):
                raise ValueError("missing development rollout")
            steps += sum(r["steps"] for r in runs)
            calls += sum(r["keyframe_calls"] for r in runs)
            episodes += len(runs)
            rates[idx] = float(np.mean([r["success"] for r in runs]))
        hits = {k: rates[i] for k, i in p["choices"].items()}
        rows.append(
            dict(task=p["task"], seed=p["seed"], success=hits, choices=p["choices"])
        )

    def metrics(row):
        y = row["success"]
        return {
            **y,
            **{"paired-" + k: y["paired"] - v for k, v in y.items() if k != "paired"},
        }

    return dict(
        steps=steps,
        episodes=episodes,
        calls=calls,
        rows=rows,
        metrics=paired_stats(rows, metrics),
        per_task={
            str(t): paired_stats([r for r in rows if r["task"] == t], metrics)
            for t in sorted({r["task"] for r in rows})
        },
    )


def _train(adapter, trained, files, jobs, workers, models, updates, seed, out, started):
    n = min(len(jobs), workers)
    if n == 1:
        _collect(adapter, trained, files, jobs)
    else:
        with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
            work = [
                pool.submit(_collect, adapter, trained, files, jobs[i::n])
                for i in range(n)
            ]
            for future in work:
                future.result()
    records = [_read(j[0]) for j in jobs]
    rows = [r for r in records if "outcomes" in r]
    cost = {k: sum(r[k] for r in records) for k in ("episodes", "steps", "calls")}
    cost.update(
        contexts=len(rows),
        early=len(records) - len(rows),
        with_history=sum(bool(r["history"]) for r in rows),
        discordant=sum(len(set(r["outcomes"])) > 1 for r in rows),
    )
    for name in ("absolute", "paired"):
        model = deepcopy(models["play"])
        fit_outcomes(
            model,
            rows,
            paired=name == "paired",
            updates=updates,
            seed=stream_seed(seed, 612),
        )
        model.save(out / f"{name}.pt")
        models[name] = TrajectoryJEPA.load(out / f"{name}.pt")
    cost["seconds"] = monotonic() - started
    return cost


def run(
    trained: Path,
    out: Path,
    adapter: TaskAdapter,
    *,
    train_repeats: int,
    train_offset: int,
    updates: int,
    offset: int,
    repeats: int,
    trials: int,
    workers: int,
    train_tasks: tuple[int, ...],
    reuse: Path | None = None,
) -> dict:
    started = monotonic()
    if (
        min(train_repeats, updates, repeats, trials, workers) < 1
        or min(offset, train_offset) < 0
        or not train_tasks
        or not set(train_tasks) <= set(adapter.tasks)
        or len(set(train_tasks)) != len(train_tasks)
        or offset + repeats > adapter.first_seed("train") - adapter.first_seed("dev")
        or train_offset + train_repeats
        > adapter.first_seed("test") - adapter.first_seed("train")
    ):
        raise ValueError("invalid paired run size or reset range")
    torch.set_num_threads(2)
    entry = _read(trained / "manifest.json")
    source = Path(entry["source"])
    base, sha, encoder = frozen_encoder(source, adapter)
    if (
        entry["environment"] != adapter.environment
        or entry["limit"] != adapter.action_limit
        or entry["world_models_sha256"] != sha
        or entry.get("train") != base["train_sha256"]
    ):
        raise ValueError("incompatible play model")
    files = (
        source / "route/route-executor.pt",
        Path(base["realizer"]["run"]) / TRACKER,
    )
    checkpoint = trained / "trajectory.pt"
    hashes = {}
    for path in (checkpoint, *files):
        with path.open("rb") as f:
            hashes[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    if reuse is not None:
        previous = _read(reuse / "manifest.json")
        if (
            previous["schema"] != "paired_routes_v1"
            or previous["hashes"] != hashes
            or previous["training_manifest"] != entry
        ):
            raise ValueError("paired checkpoints require the same prior and controller")
        for name in ("absolute", "paired"):
            path = reuse / f"{name}.pt"
            with path.open("rb") as f:
                hashes[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    first = adapter.first_seed("train") + train_offset
    jobs = [
        (out / "train" / f"task-{t}-{first + i}.json", t, first + i, bool(i % 2))
        for t in train_tasks
        for i in range(train_repeats)
    ]
    dev = [(t, s + offset) for t, s in adapter.starts("dev", repeats)]
    write_json(
        out / "manifest.json",
        dict(
            schema="paired_routes_v1",
            trained=str(trained),
            training_manifest=entry,
            hashes=hashes,
            train_starts=[j[1:] for j in jobs] if reuse is None else [],
            reuse=str(reuse) if reuse is not None else None,
            dev_starts=dev,
            updates=updates if reuse is None else 0,
            trials=trials,
            workers=workers,
            continuation="fixed_route",
            code_revision=code_revision(),
            versions={k: version(k) for k in ("torch", "ogbench", "mujoco")},
        ),
    )
    models = {"play": TrajectoryJEPA.load(checkpoint)}
    seed = entry["seed"]
    if reuse is None:
        (out / "train").mkdir()
        cost = _train(
            adapter, trained, files, jobs, workers, models, updates, seed, out, started
        )
    else:
        for name in ("absolute", "paired"):
            models[name] = TrajectoryJEPA.load(reuse / f"{name}.pt")
        cost = dict(episodes=0, steps=0, calls=0, source=str(reuse))
    write_json(out / "training.json", cost)
    paths = []
    jobs = []
    env = adapter.episodes()
    try:
        for task, start in dev:
            p = _pool(
                models, encoder, *env.reset(task, start), task, start, seed, trials
            )
            path = out / "dev" / f"task-{task}-{start}" / "pool.json"
            path.parent.mkdir(parents=True)
            write_json(path, p)
            paths.append(path)
            jobs.extend((path, i) for i in sorted(set(p["choices"].values())))
    finally:
        env.close()
    execute_routes(adapter, files, jobs, workers)
    result = dict(
        training=cost, development=_report(paths), seconds=monotonic() - started
    )
    write_json(out / "summary.json", result)
    return result
