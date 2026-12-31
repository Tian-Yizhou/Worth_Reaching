"""Learn the region graph from play, then compare its chains with goal-only execution.

All arms use the same frozen encoder, route executor and tracker. `direct` hands the
executor the goal alone. `successor` hands it the chain the successor planner generates
from all states of play (no segmentation) and then the goal, checking the plan at every
action (`SuccessorPolicy`). The earlier pool-based arms (`graph`, `time`, `observed`)
plan over settled key states. The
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
    Reach,
    RegionTest,
    TimeConfig,
    fit_duration,
    fit_hop_value,
    fit_reach_test,
    fit_region_test,
    fit_time_value,
    load,
    load_observed,
    load_time,
    observed_edges,
    region_ids,
    region_mates,
    region_sequences,
    save,
    save_observed,
    save_time,
)
from worth_reaching.models.route_executor import POINTS, RouteExecutor
from worth_reaching.models.successor import (
    POOL,
    FlowConfig,
    Mates,
    Play,
    TensorEncoder,
    fit_step_duration,
    fit_successor_flow,
    fit_successor_value,
    later,
    load_successor,
    save_successor,
)
from worth_reaching.models.training import load_weights, stream_seed
from worth_reaching.planning.region_graph import (
    BudgetPlanner,
    ObservedPlanner,
    RegionGraphPlanner,
    RegionPolicy,
    SuccessorPlanner,
    SuccessorPolicy,
)

ARMS = ("direct", "successor")
"""Earlier planners, `graph` (hops), `time` and `time-soft` (key states chosen from the
pool by a reach test with rule-made labels) and `observed` (only demonstrated
transitions), are available by name where their files exist."""
FILES = {
    "graph": "region-graph.pt",
    "time": "time-graph.pt",
    "time-soft": "time-graph.pt",
    "observed": "observed-graph.npz",
    "successor": "successor-graph.pt",
}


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
        """Merged region sequences and all settled key states, per demonstration."""
        begins = np.r_[0, e[:-1] + 1]
        keys = [
            a + np.unique([0, *same.settled(latents[a : b + 1])]).astype(np.int64)
            for a, b in zip(begins, e)
        ]
        merged = region_sequences(
            latents, e, [k - a for a, k in zip(begins, keys)], test_cpu
        )
        return merged, keys, [len(k) for k in keys]

    seqs, keys, counts = sequences_of(z, ends)
    seqs_v, keys_v, counts_v = sequences_of(zv, endsv)
    graph, graph_v = Graph(seqs), Graph(seqs_v)
    nodes, nodes_v = Graph(keys), Graph(keys_v)
    reach_pairs = Reach(nodes, region_ids(keys, seqs))
    reach_pairs_v = Reach(nodes_v, region_ids(keys_v, seqs_v))
    test.to(device)
    mates = region_mates(obs, ends, adapter.success, graph.rows, seed=seed + 1)
    node_mates = region_mates(obs, ends, adapter.success, nodes.rows, seed=seed + 2)
    reach = fit_reach_test(
        z,
        reach_pairs,
        updates=region_updates,
        seed=stream_seed(seed, 4),
        device=device,
        mates=node_mates,
    )
    duration = fit_duration(
        z,
        reach_pairs,
        adapter.action_limit,
        updates=region_updates,
        seed=stream_seed(seed, 5),
        device=device,
        mates=node_mates,
    )
    value, fit = fit_hop_value(
        z,
        obs,
        graph,
        adapter.success,
        hop,
        reach,
        seed=stream_seed(seed, 2),
        device=device,
        validation=(zv, obsv, graph_v),
        mates=mates,
    )
    time, time_fit = fit_time_value(
        z,
        obs,
        nodes,
        adapter.success,
        TimeConfig(updates=hop.updates),
        reach,
        duration,
        adapter.action_limit,
        seed=stream_seed(seed, 6),
        device=device,
        validation=(zv, obsv, nodes_v),
        mates=node_mates,
    )
    pool = z[graph.rows]
    save(
        out / "region-graph.pt", test.to("cpu"), reach.to("cpu"), value.to("cpu"), pool
    )
    save_time(
        out / "time-graph.pt",
        reach.to("cpu"),
        duration.to("cpu"),
        time.to("cpu"),
        z[nodes.rows],
        adapter.action_limit,
    )
    save_observed(
        out / "observed-graph.npz",
        z[nodes.rows],
        *observed_edges(nodes, node_mates, ends),
        adapter.action_limit,
    )
    checks = _reach_checks(zv, reach_pairs_v, reach, duration, adapter.action_limit)
    return dict(
        nodes=dict(count=len(nodes.rows), per_demo=float(len(nodes.rows) / len(keys))),
        reach=checks,
        time=time_fit,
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


def train_successor(
    adapter,
    source,
    out,
    *,
    episodes,
    region_updates,
    flow: FlowConfig,
    value_updates,
    seed,
    device,
    test_from: Path | None = None,
):
    """The region test, the successor flow, the step duration and the budgeted value.
    With `test_from`, the region test of an earlier run on the same data is reused."""
    base, sha, encoder, same = _assets(source, adapter)
    data, val = adapter.demonstrations("train"), adapter.demonstrations("val")
    if data.fingerprint != base["train_sha256"]:
        raise ValueError("training archive differs from encoder source")
    z, obs, ends = _encode_split(encoder, data, episodes)
    zv, obsv, endsv = _encode_split(encoder, val, min(len(val.ends), episodes))
    if test_from is not None:
        test = load(test_from / "region-graph.pt")[0]
    else:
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
    # Every state is a possible subgoal: play is not segmented. Region-mates are mined
    # for a random pool of states (computation).
    play, play_v = Play(ends), Play(endsv)
    rng = np.random.default_rng([seed, 16])
    pool = np.sort(rng.choice(play.size, min(play.size, POOL), replace=False))
    mates = Mates(pool, region_mates(obs, ends, adapter.success, pool, seed=seed + 2))
    limit = adapter.action_limit
    started = monotonic()
    generator, flow_fit = fit_successor_flow(
        obs,
        play,
        flow,
        limit,
        seed=stream_seed(seed, 7),
        device=device,
        mates=mates,
        validation=(obsv, play_v),
    )
    flow_seconds = monotonic() - started
    duration = fit_step_duration(
        z,
        play,
        limit,
        updates=region_updates,
        seed=stream_seed(seed, 8),
        device=device,
        mates=mates,
    )
    value, value_fit = fit_successor_value(
        z,
        obs,
        play,
        adapter.success,
        TimeConfig(updates=value_updates),
        generator,
        duration,
        adapter.action_limit,
        encode=TensorEncoder(encoder, device),
        seed=stream_seed(seed, 9),
        device=device,
        mates=mates,
        validation=(zv, obsv, play_v),
    )
    torch.save(
        dict(latent_size=test.latent_size, test=test.state_dict()),
        out / "region-test.pt",
    )
    save_successor(
        out / "successor-graph.pt",
        generator.to("cpu"),
        duration.to("cpu"),
        value.to("cpu"),
        adapter.action_limit,
    )
    # Held-out pairs at the training distances: the learned duration should track
    # the lower quantiles of the actions demonstrations took.
    check = np.random.default_rng([seed, 17])
    i = check.choice(play_v.movable, 4000)
    j = later(play_v, i, limit, check)
    learned = duration.to("cpu")(zv[i], zv[j]) * limit
    return dict(
        states=int(play.size),
        pool=int(len(pool)),
        pool_with_mate=float((mates.rows[:, 0] >= 0).mean()),
        flow=dict(flow_fit, seconds=flow_seconds),
        duration=dict(
            demonstrated_actions=np.quantile(j - i, [0.1, 0.5, 0.9]).round(1).tolist(),
            learned_actions=np.quantile(learned, [0.1, 0.5, 0.9]).round(1).tolist(),
            share_learned_below_demonstrated=float(np.mean(learned <= j - i)),
        ),
        value=value_fit,
        region_test=str(test_from) if test_from is not None else "fitted",
        world_models_sha256=sha,
    )


def build_observed(adapter, source, run: Path, *, episodes: int, seed: int) -> None:
    """The observed graph of a run trained before it was saved: the same key states and
    region-mates, recomputed (training data only)."""
    _, _, encoder, same = _assets(source, adapter)
    data = adapter.demonstrations("train")
    z, obs, ends = _encode_split(encoder, data, episodes)
    begins = np.r_[0, ends[:-1] + 1]
    keys = [
        a + np.unique([0, *same.settled(z[a : b + 1])]).astype(np.int64)
        for a, b in zip(begins, ends)
    ]
    nodes = Graph(keys)
    mates = region_mates(obs, ends, adapter.success, nodes.rows, seed=seed + 2)
    save_observed(
        run / "observed-graph.npz",
        z[nodes.rows],
        *observed_edges(nodes, mates, ends),
        adapter.action_limit,
    )


def _reach_checks(z, pairs: Reach, reach, duration, limit) -> dict:
    """Held-out demonstrations: the reach test on nodes at most one change ahead, two
    or more changes ahead and random; the learned duration against the actions the
    demonstration took (its lower quantiles are what the duration should track)."""
    rng = np.random.default_rng(31)
    rows = pairs.graph.rows
    near_i, near_j = pairs.near(4000, rng)
    far_i, far_j = pairs.far(4000, rng)
    ri, rj = rng.integers(0, len(rows), (2, 4000))
    p = {
        name: float(np.mean(reach(z[rows[i]], z[rows[j]]) >= 0.5))
        for name, (i, j) in dict(
            near=(near_i, near_j), far=(far_i, far_j), random=(ri, rj)
        ).items()
    }
    taken = (rows[near_j] - rows[near_i]).astype(float)
    learned = duration(z[rows[near_i]], z[rows[near_j]]) * limit
    return dict(
        accepted=p,
        demonstrated_actions=np.quantile(taken, [0.1, 0.5, 0.9]).round(1).tolist(),
        learned_actions=np.quantile(learned, [0.1, 0.5, 0.9]).round(1).tolist(),
        share_learned_below_demonstrated=float(np.mean(learned <= taken)),
    )


def _policy(assets, task, start, arm, seed):
    encoder, same, executor, tracker, test, edge, value, pool = assets[:8]
    extras = assets[8]

    def encode(x):
        return encoder.encode_observations(np.asarray(x, np.float32)[None])[0]

    planner = None
    if arm == "graph":
        planner = RegionGraphPlanner(edge, value, pool, test)
    elif arm in ("time", "time-soft"):
        reach, duration, time, nodes, _ = extras["time"]
        planner = BudgetPlanner(
            reach,
            duration,
            time,
            nodes,
            extras["limit"],
            value,
            soft=arm == "time-soft",
        )
    elif arm == "observed":
        planner = ObservedPlanner(test, *extras["observed"][:4], extras["limit"], value)
    elif arm == "successor":
        flow, duration, time, limit = extras["successor"]
        planner = SuccessorPlanner(
            flow,
            duration,
            time,
            test,
            limit,
            encoder.encode_observations,
            seed=stream_seed(seed, task, start, 3),
        )
        return SuccessorPolicy(
            planner,
            encode,
            executor,
            tracker,
            stream_seed(seed, task, start),
            limit=limit,
            window=POINTS,
        )
    return RegionPolicy(
        planner,
        encode,
        test,
        same,
        executor,
        tracker,
        stream_seed(seed, task, start),
        limit=extras.get("limit", 1),
        window=POINTS,
    )


def _load_assets(adapter, source, model):
    torch.set_num_threads(2)
    base, _, encoder, same = _assets(source, adapter)
    executor = RouteExecutor.load(source / "route/route-executor.pt")
    tracker = tracker_from_weights(
        load_weights(Path(base["realizer"]["run"]) / TRACKER)
    )
    extras: dict = {}
    if (model.parent / "region-graph.pt").exists():
        test, edge, value, pool = load(model.parent / "region-graph.pt")
    else:
        saved = torch.load(model.parent / "region-test.pt", weights_only=False)
        test = RegionTest(saved["latent_size"])
        test.load_state_dict(saved["test"])
        test, edge, value, pool = test.eval(), None, None, None
    if (model.parent / "successor-graph.pt").exists():
        extras["successor"] = load_successor(model.parent / "successor-graph.pt")
        extras["limit"] = extras["successor"][3]
    if (model.parent / "time-graph.pt").exists():
        extras["time"] = load_time(model.parent / "time-graph.pt")
        extras["limit"] = extras["time"][4]
    if (model.parent / "observed-graph.npz").exists():
        extras["observed"] = load_observed(model.parent / "observed-graph.npz")
        extras["limit"] = extras["observed"][4]
    return (encoder, same, executor, tracker, test, edge, value, pool, extras)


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


def first_decisions(adapter, source, model, starts, seed=0) -> dict:
    """The first chain of each planner at each development start, without acting."""
    assets = _load_assets(adapter, source, model)
    encoder, (test, edge, value, pool) = assets[0], assets[4:8]
    extras = assets[8]
    planners = {}
    if edge is not None:
        planners["graph"] = RegionGraphPlanner(edge, value, pool, test)
    if "time" in extras:
        reach, duration, time, nodes, limit = extras["time"]
        planners["time"] = BudgetPlanner(reach, duration, time, nodes, limit, value)
    if "observed" in extras:
        planners["observed"] = ObservedPlanner(
            test, *extras["observed"][:4], extras["limit"], value
        )
    if "successor" in extras:
        flow, duration, time, limit = extras["successor"]
        planners["successor"] = SuccessorPlanner(
            flow,
            duration,
            time,
            test,
            limit,
            encoder.encode_observations,
            seed=stream_seed(seed, 0, 3),
        )
    env, out = adapter.episodes(), {}
    try:
        for task, start in starts:
            obs, goal = env.reset(task, start)
            z, g = encoder.encode_observations(np.stack([obs, goal]).astype(np.float32))
            for name, planner in planners.items():
                if isinstance(planner, SuccessorPlanner):
                    chain = planner.chain(
                        obs.astype(np.float32), goal.astype(np.float32)
                    )
                else:
                    chain = planner.chain(z, g)
                out.setdefault(name, {}).setdefault(str(task), []).append(
                    dict(
                        seed=start,
                        values=[round(h, 3) for h in chain.hops],
                        actions=[round(d) for d in chain.durations],
                        reason=chain.reason,
                    )
                )
    finally:
        env.close()
    return out


def evaluate(adapter, source, model, out, starts, workers, seed, arms=None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    arms = [
        a for a in (arms or ARMS) if a == "direct" or (model.parent / FILES[a]).exists()
    ]
    jobs = [
        (out / f"task-{t}-{s}-{arm}.json", t, s, arm) for t, s in starts for arm in arms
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
        d = {arm: float(row[arm]["success"]) for arm in arms}
        if "direct" in arms:
            for arm in arms:
                if arm != "direct":
                    d[f"{arm}-direct"] = d[arm] - d["direct"]
        return d

    return dict(
        overall=paired_stats(rows, effects),
        per_task={
            str(t): paired_stats([r for r in rows if r["task"] == t], effects)
            for t in sorted({r["task"] for r in rows})
        },
        steps={arm: sum(r[arm]["steps"] for r in rows) for arm in arms},
        nodes_per_decision={
            arm: float(np.mean([d["nodes"] for r in rows for d in r[arm]["decisions"]]))
            for arm in arms
        },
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
    arms: tuple[str, ...] | None = None,
    flow_updates: int = FlowConfig.updates,
    test_from: Path | None = None,
    earlier: bool = False,
) -> dict:
    """Train the successor graph (and with `earlier` the earlier planners' models), or
    reuse a run's models, then evaluate the arms on development starts."""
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
        schema="region_graph_v2",
        environment=adapter.environment,
        source=str(source),
        episodes=episodes,
        region_updates=region_updates,
        hop=hop.__repr__(),
        flow=repr(FlowConfig(updates=flow_updates)),
        test_from=None if test_from is None else str(test_from),
        earlier=earlier,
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
        if earlier:
            result["earlier"] = train(
                adapter,
                source,
                out,
                episodes=episodes,
                region_updates=region_updates,
                hop=hop,
                seed=seed,
                device=device,
            )
        result["offline"] = train_successor(
            adapter,
            source,
            out,
            episodes=episodes,
            region_updates=region_updates,
            flow=FlowConfig(updates=flow_updates),
            value_updates=hop_updates,
            seed=seed,
            device=device,
            test_from=test_from,
        )
        model = out / "successor-graph.pt"
    else:
        model = reuse / "successor-graph.pt"
        if (reuse / "time-graph.pt").exists() and not (
            reuse / "observed-graph.npz"
        ).exists():
            build_observed(adapter, source, reuse, episodes=episodes, seed=seed)
    starts = [(t, s + offset) for t, s in adapter.starts("dev", repeats) if t in tasks]
    if starts:
        result["first_decisions"] = first_decisions(
            adapter, source, model, starts, seed
        )
        result["development"] = evaluate(
            adapter, source, model, out / "dev", starts, workers, seed, arms
        )
    result["seconds"] = monotonic() - started
    write_json(out / "summary.json", result)
    return result
