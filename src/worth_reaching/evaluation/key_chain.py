"""Train and evaluate the key-chain planner on a finished run (`wr key-chain`).

From a scene-options run with an abstract world model and a realizer (`trained`) and
its route-executor directory (`route`: the `Same` network and the key changes it
found), this finds the training demonstrations' key points, trains the reach network,
the chain completion and the chain value on goal-conditioned chains
(`models/key_chain.py`) and a route executor whose points are key changes, then plays
the planner
(`planning/key_chain.py`) from the evaluation starts. The realizer's tracker moves
toward the route executor's keyframes.

Writes to `out`: `key-chain.pt`, `route-executor.pt`, `manifest.json`,
`attempts.jsonl.gz` and `summary.json`. Models already in `out`, or in `models_from` /
`executor_from`, are reused.
"""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from worth_reaching.adapters.base import TaskAdapter
from worth_reaching.data.artifacts import code_revision, write_json
from worth_reaching.evaluation.abstraction import load_abstraction, world_models_sha
from worth_reaching.evaluation.realization import REALIZATION, load_realizer
from worth_reaching.models.key_chain import (
    ChainConfig,
    Chains,
    KeyChainModels,
    fit_key_chains,
)
from worth_reaching.models.realization import Realization, RealizationConfig
from worth_reaching.models.route_executor import RouteExecutor, fit_route_executor
from worth_reaching.models.same import Same
from worth_reaching.models.training import load_weights, stream_seed
from worth_reaching.planning.key_chain import KeyChainPlanner

SCHEMA = "key_chain_v3"
MODELS, EXECUTOR = "key-chain.pt", "route-executor.pt"

_WORKER: dict = {}


def _start_worker(
    models, abstract, same, route, tracker, adapter, samples, replan, seed
):
    torch.set_num_threads(1)
    _WORKER.update(
        seed=seed,
        models=models,
        abstract=abstract,
        same=same,
        route=route,
        tracker=tracker,
        env=adapter.episodes(),
        limit=adapter.action_limit,
        samples=samples,
        replan=replan,
    )


def _encode(observation):
    return _WORKER["abstract"].encode_observations(
        np.asarray(observation, np.float32)[None]
    )[0]


def _play(batch: list[tuple[int, int]]) -> list[dict]:
    w, rows = _WORKER, []
    for task, seed in batch:
        observation, goal = w["env"].reset(task, seed)
        planner = KeyChainPlanner(
            w["models"],
            _encode,
            w["same"],
            w["route"],
            w["tracker"],
            stream_seed(w["seed"], task, seed),
            w["limit"],
            samples=w["samples"],
            replan=w["replan"],
        )
        success, step = False, 0
        for step in range(1, w["limit"] + 1):
            observation, success, done = w["env"].step(planner(observation, goal))
            if success or done:
                break
        decisions = planner.log.decisions
        rows.append(
            {
                "task": task,
                "seed": seed,
                "success": bool(success),
                "steps": step,
                "decisions": len(decisions),
                "triggers": planner.log.triggers,
                "first_points": decisions[0]["points"] if decisions else None,
                "direct_share": float(np.mean([d["direct"] for d in decisions]))
                if decisions
                else None,
                "decision_log": decisions,
            }
        )
    return rows


def _summary(rows: list[dict]) -> dict:
    return {
        "episodes": len(rows),
        "success": float(np.mean([r["success"] for r in rows])),
        "mean_steps_success": float(np.mean([r["steps"] for r in rows if r["success"]]))
        if any(r["success"] for r in rows)
        else None,
        "mean_decisions": float(np.mean([r["decisions"] for r in rows])),
        "mean_first_points": float(np.mean([r["first_points"] for r in rows])),
        "direct_share": float(np.mean([r["direct_share"] for r in rows])),
    }


def run(
    trained: Path,
    route_dir: Path,
    out: Path,
    adapter: TaskAdapter,
    *,
    split: str,
    tasks: tuple[int, ...],
    repeats: int,
    workers: int = 1,
    config: ChainConfig = ChainConfig(),
    executor_updates: int = 100_000,
    samples: int = 32,
    models_from: Path | None = None,
    executor_from: Path | None = None,
) -> dict:
    from worth_reaching.evaluation.scene_options import load_regions

    manifest = json.loads((trained / "manifest.json").read_text())
    if manifest.get("realizer") is None:
        raise ValueError(f"{trained} has no realizer: train it with --realize")
    route_entry = json.loads((route_dir / "manifest.json").read_text())
    if route_entry.get("world_models_sha256") != world_models_sha(
        manifest["abstraction"]
    ):
        raise ValueError(f"{route_dir} was trained on a different abstract world model")
    out.mkdir(parents=True, exist_ok=True)
    full, _, _ = load_regions(Path(manifest["regions_run"]))
    abstract, _ = load_abstraction(manifest["abstraction"], full)
    seed = int(abstract.config.seed)
    data = adapter.demonstrations("train")
    latents = abstract.encode_observations(data.observations).astype(np.float32)
    changes = np.load(route_dir / "key-changes.npz")
    same = Same.load(route_dir / "same.pt", latents.shape[1])
    same.rest = tuple(changes["rest"])
    chains = Chains.build(data, latents, same, adapter.success)
    print(
        f"chains: {chains.key_count} key points in {len(chains.points)} "
        f"demonstrations, {len(chains.alike[1])} alike pairs",
        flush=True,
    )
    held_data = adapter.demonstrations("val")
    held_latents = abstract.encode_observations(held_data.observations).astype(
        np.float32
    )
    held_chains = Chains.build(held_data, held_latents, same, adapter.success)

    def log(model, step=None, loss=None, held=None):
        if step is None:
            print(model, flush=True)
            return
        tail = "" if held is None else f", validation {held:.4f}"
        print(f"{model} update {step}: loss {loss:.4f}{tail}", flush=True)

    source = models_from / MODELS if models_from is not None else out / MODELS
    if source.exists():
        models = KeyChainModels.load(source)
    else:
        models = fit_key_chains(
            chains,
            latents,
            adapter.action_limit,
            config,
            seed,
            log,
            held=(held_chains, held_latents),
        )
        models.save(out / MODELS)

    realization = Realization.from_weights(
        load_weights(Path(manifest["realizer"]["run"]) / REALIZATION)
    )
    executor_path = (
        executor_from / EXECUTOR if executor_from is not None else out / EXECUTOR
    )
    if executor_path.exists():
        route = RouteExecutor.load(executor_path)
    else:
        route_config = RealizationConfig(updates=executor_updates)
        route = fit_route_executor(
            data,
            latents,
            (realization.mean, realization.scale, realization.step_scale),
            seed=seed,
            longest=adapter.action_limit,
            out=out / "checkpoints" / "route",
            config=route_config,
            chains=changes["next_change"],
        )
        route.save(out / EXECUTOR, route_config, {})
    replan = manifest["realizer"].get("replan", 16)
    tracker = load_realizer(
        manifest["realizer"], manifest["abstraction"], full, replan
    ).tracker

    first = adapter.first_seed(split)
    starts = [(task, s) for task in tasks for s in range(first, first + repeats)]
    write_json(
        out / "manifest.json",
        {
            "schema": SCHEMA,
            "environment": adapter.environment,
            "trained_run": str(trained),
            "route_run": str(route_dir),
            "world_models_sha256": world_models_sha(manifest["abstraction"]),
            "models": str(source if source.exists() else out / MODELS),
            "executor": str(executor_path),
            "config": asdict(config),
            "executor_updates": executor_updates,
            "samples": samples,
            "replan": replan,
            "chains": {
                "demonstrations": len(chains.points),
                "key_points": chains.key_count,
                "alike_pairs": int(len(chains.alike[1])),
            },
            "evaluation": {
                "split": split,
                "tasks": list(tasks),
                "repeats": repeats,
                "action_limit": adapter.action_limit,
            },
            "code_revision": code_revision(),
        },
    )
    shards = [starts[i::workers] for i in range(min(workers, len(starts)))]
    with ProcessPoolExecutor(
        len(shards),
        mp_context=get_context("spawn"),
        initializer=_start_worker,
        initargs=(
            models,
            abstract,
            same,
            route,
            tracker,
            adapter,
            samples,
            replan,
            seed,
        ),
    ) as pool:
        rows = [row for shard in pool.map(_play, shards) for row in shard]
    rows.sort(key=lambda row: (row["task"], row["seed"]))
    with gzip.open(out / "attempts.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    summary = {
        **_summary(rows),
        "per_task": {
            str(task): _summary([r for r in rows if r["task"] == task])
            for task in tasks
        },
    }
    write_json(out / "summary.json", summary)
    return summary
