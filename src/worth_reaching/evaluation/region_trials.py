"""Learn which next targets contribute to final success from the executor's own trials.

The region graph (`wr region-graph`) gives the structure: which states can directly
follow which. Here the frozen executor acts at training resets, which lie between the
development and test seeds. The success value is fitted on its decisions, labelled with
each episode's terminal success. Round 0 follows the hop planner and explores. Each
later round follows the success value fitted on all earlier trials and explores, and
the value is refitted on all trials. The trials are interactions with the simulator;
their count is reported as a cost and never counted as offline evidence.

Evaluation compares, at the same development starts with the same executor: `direct`
(the goal alone), `graph` (the hop planner) and `success` (the last success value,
without exploration). The success test labels training episodes only through the
environment's own termination; at evaluation the planner sees public observations,
the goal and its learned models.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from worth_reaching.adapters.base import TaskAdapter
from worth_reaching.data.artifacts import code_revision, write_json
from worth_reaching.evaluation.paired import paired_stats
from worth_reaching.evaluation.region_graph import _load_assets
from worth_reaching.models.route_executor import POINTS
from worth_reaching.models.success_value import fit_success, load, save
from worth_reaching.models.training import stream_seed
from worth_reaching.planning.region_graph import (
    RegionGraphPlanner,
    RegionPolicy,
    SuccessPlanner,
)

ARMS = ("direct", "graph", "success")


def _agent(assets, success, task, start, arm, seed, explore, limit):
    encoder, same, executor, tracker, test, edge, value, pool = assets[:8]

    def encode(x):
        return encoder.encode_observations(np.asarray(x, np.float32)[None])[0]

    graph = RegionGraphPlanner(edge, value, pool, test)
    planner = None
    if arm == "graph":
        planner = graph
    elif arm in ("success", "trial"):
        planner = SuccessPlanner(
            graph,
            success,
            explore=explore if arm == "trial" else 0.0,
            seed=stream_seed(seed, task, start, 9),
        )
    return RegionPolicy(
        planner,
        encode,
        test,
        same,
        executor,
        tracker,
        stream_seed(seed, task, start),
        limit=limit,
        window=POINTS,
    )


def _worker(adapter, source, graph_model, jobs, seed):
    torch.set_num_threads(2)
    assets = _load_assets(adapter, source, graph_model)
    values: dict = {None: None}
    env = adapter.episodes()
    try:
        for path, task, start, arm, success_path, explore in jobs:
            if path.exists():
                continue
            if success_path not in values:
                values[success_path] = load(success_path)
            agent = _agent(
                assets,
                values[success_path],
                task,
                start,
                arm,
                seed,
                explore,
                adapter.action_limit,
            )
            obs, goal = env.reset(task, start)
            hit = False
            for step in range(1, adapter.action_limit + 1):
                obs, hit, done = env.step(agent(obs, goal))
                if hit or done:
                    break
            if agent.samples:
                np.savez(
                    path.with_suffix(".npz"),
                    **{
                        k: np.stack([np.asarray(s[k]) for s in agent.samples])
                        for k in agent.samples[0]
                    },
                )
            write_json(
                path,
                dict(
                    task=task,
                    seed=start,
                    arm=arm,
                    success=bool(hit),
                    steps=step,
                    decisions=agent.decisions,
                ),
            )
    finally:
        env.close()


def _run(adapter, source, graph_model, jobs, workers, seed):
    for path, *_ in jobs:
        path.parent.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not j[0].exists()]
    n = max(1, min(workers, len(todo)))
    if not todo:
        return
    if n == 1:
        _worker(adapter, source, graph_model, todo, seed)
        return
    with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
        for future in [
            pool.submit(_worker, adapter, source, graph_model, todo[i::n], seed)
            for i in range(n)
        ]:
            future.result()


def trial_samples(paths: list[Path]) -> dict:
    """Decisions of trial episodes, each with its episode's terminal success."""
    keys = ("z", "n", "g", "b", "f")
    rows = {k: [] for k in (*keys, "y", "episode")}
    for e, path in enumerate(paths):
        if not path.with_suffix(".npz").exists():
            continue
        record = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz")) as d:
            for k in keys:
                rows[k].append(d[k])
            count = len(d["b"])
        rows["y"].append(np.full(count, float(record["success"])))
        rows["episode"].append(np.full(count, e))
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in rows.items()}


def _evaluate(adapter, source, graph_model, out, starts, success_path, workers, seed):
    jobs = [
        (
            out / f"task-{t}-{s}-{arm}.json",
            t,
            s,
            arm,
            success_path if arm == "success" else None,
            0.0,
        )
        for t, s in starts
        for arm in ARMS
    ]
    _run(adapter, source, graph_model, jobs, workers, seed)
    rows = {}
    for path, task, start, arm, *_ in jobs:
        record = json.loads(path.read_text())
        rows.setdefault((task, start), dict(task=task, seed=start))[arm] = record
    rows = list(rows.values())

    def effects(row):
        d = {arm: float(row[arm]["success"]) for arm in ARMS}
        d["success-direct"] = d["success"] - d["direct"]
        d["success-graph"] = d["success"] - d["graph"]
        d["graph-direct"] = d["graph"] - d["direct"]
        return d

    return dict(
        overall=paired_stats(rows, effects),
        per_task={
            str(t): paired_stats([r for r in rows if r["task"] == t], effects)
            for t in sorted({r["task"] for r in rows})
        },
        steps={arm: sum(r[arm]["steps"] for r in rows) for arm in ARMS},
        nodes_per_decision={
            arm: float(np.mean([d["nodes"] for r in rows for d in r[arm]["decisions"]]))
            for arm in ARMS
        },
    )


def run(
    source: Path,
    graph_run: Path,
    out: Path,
    adapter: TaskAdapter,
    *,
    rounds: int,
    trial_repeats: int,
    explore: float,
    updates: int,
    repeats: int,
    offset: int,
    tasks: tuple[int, ...],
    workers: int,
    seed: int,
) -> dict:
    started = monotonic()
    if min(rounds, trial_repeats, updates, workers) < 1 or min(repeats, offset) < 0:
        raise ValueError("invalid sizes")
    if not 0 <= explore < 1:
        raise ValueError("explore is a share of decisions")
    span = adapter.first_seed("test") - adapter.first_seed("train")
    if rounds * trial_repeats > span:
        raise ValueError("trial starts reach the test seeds")
    if repeats + offset > adapter.first_seed("train") - adapter.first_seed("dev"):
        raise ValueError("development starts overlap the training seeds")
    graph_model = graph_run / "region-graph.pt"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    entry = dict(
        schema="region_trials_v1",
        environment=adapter.environment,
        source=str(source),
        graph=str(graph_run),
        rounds=rounds,
        trial_repeats=trial_repeats,
        explore=explore,
        updates=updates,
        seed=seed,
        repeats=repeats,
        offset=offset,
        tasks=list(tasks),
        limit=adapter.action_limit,
        window=POINTS,
        code_revision=code_revision(),
    )
    manifest = out / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if {k: v for k, v in old.items() if k != "code_revision"} != {
            k: v for k, v in entry.items() if k != "code_revision"
        }:
            raise ValueError("the output directory holds a different run")
    write_json(manifest, entry)
    success_path, history, trials = None, [], []
    for r in range(rounds):
        starts = [
            (t, s + r * trial_repeats)
            for t, s in adapter.starts("train", trial_repeats)
            if t in tasks
        ]
        jobs = [
            (
                out / f"trials/round-{r}/task-{t}-{s}.json",
                t,
                s,
                "trial",
                success_path,
                explore,
            )
            for t, s in starts
        ]
        _run(adapter, source, graph_model, jobs, workers, seed)
        trials += [j[0] for j in jobs]
        torch.set_num_threads(8)
        success, fit = fit_success(
            trial_samples(trials),
            updates=updates,
            seed=stream_seed(seed, 21, r),
            device=device,
        )
        success_path = out / f"success-{r}.pt"
        save(success_path, success.to("cpu"))
        records = [json.loads(j[0].read_text()) for j in jobs]
        history.append(
            dict(
                round=r,
                episodes=len(records),
                success=float(np.mean([x["success"] for x in records])),
                actions=int(sum(x["steps"] for x in records)),
                fit=fit,
            )
        )
    result: dict = dict(
        rounds=history,
        interactions=dict(
            episodes=sum(h["episodes"] for h in history),
            actions=sum(h["actions"] for h in history),
        ),
    )
    starts = [(t, s + offset) for t, s in adapter.starts("dev", repeats) if t in tasks]
    if starts:
        result["development"] = _evaluate(
            adapter,
            source,
            graph_model,
            out / "dev",
            starts,
            success_path,
            workers,
            seed,
        )
    result["seconds"] = monotonic() - started
    write_json(out / "summary.json", result)
    return result
