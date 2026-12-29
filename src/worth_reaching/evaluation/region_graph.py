"""Learn the region graph from play, then compare its chains with goal-only execution.

Both arms use the same frozen encoder, route executor and tracker. `direct` hands the
executor the goal alone. `graph` hands it the planned chain of key regions and then the
goal, and replans on reaching the next node or when that node is two changes away. The
success test labels pairs of demonstration states during training only. At evaluation
the planner sees public observations, the goal and its own learned models.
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
from worth_reaching.evaluation.realization import TRACKER
from worth_reaching.evaluation.trajectory_jepa import _assets
from worth_reaching.models.realization import tracker_from_weights
from worth_reaching.models.region_graph import (
    Graph,
    HopConfig,
    fit_edge_test,
    fit_hop_value,
    fit_region_test,
    load,
    region_mates,
    region_sequences,
    save,
)
from worth_reaching.models.route_executor import RouteExecutor
from worth_reaching.models.training import load_weights, stream_seed
from worth_reaching.planning.region_graph import RegionGraphPlanner, RegionPolicy

ARMS = ("direct", "graph")


def _encode_split(encoder, data, episodes):
    ends = data.ends[:episodes]
    stop = int(ends[-1]) + 1
    obs = data.observations[:stop]
    return encoder.encode_observations(obs).astype(np.float32), obs, ends


def _sequence_stats(sequences, raw_counts):
    kept = np.array([len(s) for s in sequences])
    return dict(
        nodes_per_demo=float(kept.mean()),
        settled_per_demo=float(np.mean(raw_counts)),
        merged_share=float(1 - kept.sum() / max(1, np.sum(raw_counts))),
    )


def train(adapter, source, out, *, episodes, region_updates, hop, seed, device):
    base, sha, encoder, same = _assets(source, adapter)
    data, val = adapter.demonstrations("train"), adapter.demonstrations("val")
    if data.fingerprint != base["train_sha256"]:
        raise ValueError("training archive differs from encoder source")
    z, obs, ends = _encode_split(encoder, data, episodes)
    zv, obsv, endsv = _encode_split(encoder, val, min(len(val.ends), episodes))
    rng = np.random.default_rng([seed, 6])
    anchor = rng.choice(len(obs), min(len(obs), 20_000), replace=False)
    anchors = (anchor, region_mates(obs, ends, adapter.success, anchor, seed=seed))
    test = fit_region_test(
        z,
        ends,
        obs,
        adapter.success,
        updates=region_updates,
        seed=seed,
        device=device,
        anchors=anchors,
    )
    test_cpu = test.to("cpu")

    def sequences_of(latents, e):
        counts = []

        def settled(x):
            points = same.settled(x)
            counts.append(len(np.unique([0, *points])))
            return points

        return region_sequences(latents, e, settled, test_cpu), counts

    seqs, counts = sequences_of(z, ends)
    seqs_v, counts_v = sequences_of(zv, endsv)
    graph, graph_v = Graph(seqs), Graph(seqs_v)
    test.to(device)
    mates = region_mates(obs, ends, adapter.success, graph.rows, seed=seed + 1)
    edge = fit_edge_test(
        z,
        graph,
        updates=region_updates,
        seed=stream_seed(seed, 4),
        device=device,
        mates=mates,
    )
    value, fit = fit_hop_value(
        z,
        obs,
        graph,
        adapter.success,
        hop,
        edge,
        seed=stream_seed(seed, 2),
        device=device,
        validation=(zv, obsv, graph_v),
        mates=mates,
    )
    pool = z[graph.rows]
    save(out / "region-graph.pt", test.to("cpu"), edge.to("cpu"), value.to("cpu"), pool)
    return dict(
        mates=dict(
            anchors_with_mate=float((anchors[1][:, 0] >= 0).mean()),
            nodes_with_mate=float((mates[:, 0] >= 0).mean()),
        ),
        train=_sequence_stats(seqs, counts),
        val=_sequence_stats(seqs_v, counts_v),
        pool=len(pool),
        value=fit,
        world_models_sha256=sha,
    )


def _policy(assets, task, start, arm, seed):
    encoder, same, executor, tracker, test, edge, value, pool = assets

    def encode(x):
        return encoder.encode_observations(np.asarray(x, np.float32)[None])[0]

    planner = RegionGraphPlanner(edge, value, pool, test) if arm == "graph" else None
    return RegionPolicy(
        planner, encode, test, same, executor, tracker, stream_seed(seed, task, start)
    )


def _load_assets(adapter, source, model):
    torch.set_num_threads(2)
    base, _, encoder, same = _assets(source, adapter)
    executor = RouteExecutor.load(source / "route/route-executor.pt")
    tracker = tracker_from_weights(
        load_weights(Path(base["realizer"]["run"]) / TRACKER)
    )
    test, edge, value, pool = load(model)
    return encoder, same, executor, tracker, test, edge, value, pool


def _rollouts(adapter, source, model, jobs, seed):
    assets = _load_assets(adapter, source, model)
    env = adapter.episodes()
    try:
        for path, task, start, arm in jobs:
            if path.exists():
                continue
            obs, goal = env.reset(task, start)
            agent = _policy(assets, task, start, arm, seed)
            hit = False
            for step in range(1, adapter.action_limit + 1):
                obs, hit, done = env.step(agent(obs, goal))
                if hit or done:
                    break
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


def first_decisions(adapter, source, model, starts) -> dict:
    """The first chain at each development start, without acting."""
    encoder, *_, test, edge, value, pool = _load_assets(adapter, source, model)
    planner = RegionGraphPlanner(edge, value, pool, test)
    env, out = adapter.episodes(), {}
    try:
        for task, start in starts:
            obs, goal = env.reset(task, start)
            z, g = encoder.encode_observations(np.stack([obs, goal]).astype(np.float32))
            chain = planner.chain(z, g)
            out.setdefault(str(task), []).append(
                dict(
                    seed=start,
                    hops=[round(h, 2) for h in chain.hops],
                    reason=chain.reason,
                )
            )
    finally:
        env.close()
    return out


def evaluate(adapter, source, model, out, starts, workers, seed) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (out / f"task-{t}-{s}-{arm}.json", t, s, arm) for t, s in starts for arm in ARMS
    ]
    n = max(1, min(workers, len(jobs)))
    if n == 1:
        _rollouts(adapter, source, model, jobs, seed)
    else:
        with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
            for future in [
                pool.submit(_rollouts, adapter, source, model, jobs[i::n], seed)
                for i in range(n)
            ]:
                future.result()
    rows = {}
    for path, task, start, arm in jobs:
        record = json.loads(path.read_text())
        rows.setdefault((task, start), dict(task=task, seed=start))[arm] = record
    rows = list(rows.values())

    def effects(row):
        d = {arm: float(row[arm]["success"]) for arm in ARMS}
        d["graph-direct"] = d["graph"] - d["direct"]
        return d

    return dict(
        overall=paired_stats(rows, effects),
        per_task={
            str(t): paired_stats([r for r in rows if r["task"] == t], effects)
            for t in sorted({r["task"] for r in rows})
        },
        steps={arm: sum(r[arm]["steps"] for r in rows) for arm in ARMS},
    )


def run(
    source: Path,
    out: Path,
    adapter: TaskAdapter,
    *,
    episodes: int,
    region_updates: int,
    hop_updates: int,
    seed: int,
    repeats: int,
    offset: int,
    tasks: tuple[int, ...],
    workers: int,
    reuse: Path | None = None,
) -> dict:
    started = monotonic()
    if (
        min(episodes, region_updates, hop_updates, workers) < 1
        or min(repeats, offset) < 0
    ):
        raise ValueError("invalid sizes")
    if repeats + offset > adapter.first_seed("train") - adapter.first_seed("dev"):
        raise ValueError("development starts overlap the training seeds")
    if out.exists() and any(p.name != "dev" for p in out.iterdir()):
        raise ValueError("use a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hop = HopConfig(updates=hop_updates)
    entry = dict(
        schema="region_graph_v1",
        environment=adapter.environment,
        source=str(source),
        episodes=episodes,
        region_updates=region_updates,
        hop=hop.__repr__(),
        seed=seed,
        repeats=repeats,
        offset=offset,
        tasks=list(tasks),
        split="dev",
        limit=adapter.action_limit,
        device=device,
        reuse=None if reuse is None else str(reuse),
        code_revision=code_revision(),
    )
    write_json(out / "manifest.json", entry)
    result: dict = {}
    if reuse is None:
        torch.manual_seed(seed)
        result["offline"] = train(
            adapter,
            source,
            out,
            episodes=episodes,
            region_updates=region_updates,
            hop=hop,
            seed=seed,
            device=device,
        )
        model = out / "region-graph.pt"
    else:
        model = reuse / "region-graph.pt"
    starts = [(t, s + offset) for t, s in adapter.starts("dev", repeats) if t in tasks]
    if starts:
        result["first_decisions"] = first_decisions(adapter, source, model, starts)
        result["development"] = evaluate(
            adapter, source, model, out / "dev", starts, workers, seed
        )
    result["seconds"] = monotonic() - started
    write_json(out / "summary.json", result)
    return result
