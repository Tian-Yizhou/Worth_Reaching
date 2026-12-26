"""Train the route executor on a finished scene-options run (`wr scene-route-executor`).

From the run: the abstract world model (routes live in its latent), the realizer (its
normalization; its tracker executes the keyframes) and, through the regions run, the
full world model and the latent-goal GCIVL executor, whose value scores contribution.
Demonstrations and the success test come from the task adapter. Weighted by
contribution unless `weighted` is false (the ablation).

Writes to `out`: `same.pt` and `key-changes.npz` (weighted only), `route-executor.pt`
and `manifest.json`. Evaluate with `wr scene-options --trained RUN --realize
--realize-route OUT --arms offline/fast_floor_route@0.001`.
"""

import json
from pathlib import Path

import numpy as np

from worth_reaching.adapters.base import TaskAdapter
from worth_reaching.data.artifacts import code_revision, write_json
from worth_reaching.evaluation.abstraction import load_abstraction, world_models_sha
from worth_reaching.evaluation.realization import REALIZATION
from worth_reaching.models.contribution import ProgressWeight, next_changes
from worth_reaching.models.realization import Realization, RealizationConfig
from worth_reaching.models.route_executor import RouteExecutor, fit_route_executor
from worth_reaching.models.same import fit_same
from worth_reaching.models.training import load_weights

SCHEMA = "route_executor_v1"
WEIGHTS = "route-executor.pt"


def run(
    trained: Path,
    out: Path,
    adapter: TaskAdapter,
    *,
    updates: int = 100_000,
    weighted: bool = True,
    same_updates: int = 4000,
) -> dict:
    from worth_reaching.evaluation.scene_options import load_regions

    manifest = json.loads((trained / "manifest.json").read_text())
    if manifest.get("realizer") is None:
        raise ValueError(f"{trained} has no realizer: train it with --realize")
    out.mkdir(parents=True, exist_ok=True)
    full, executor, _ = load_regions(Path(manifest["regions_run"]))
    abstract, _ = load_abstraction(manifest["abstraction"], full)
    realization = Realization.from_weights(
        load_weights(Path(manifest["realizer"]["run"]) / REALIZATION)
    )
    seed = int(abstract.config.seed)
    data = adapter.demonstrations("train")
    regions = abstract.encode_observations(data.observations).astype(np.float32)
    contribution = None
    if weighted:
        same = fit_same(abstract, adapter, seed, updates=same_updates, latents=regions)
        same.save(out / "same.pt")
        changes = next_changes(same, regions, data.ends)
        np.savez_compressed(
            out / "key-changes.npz", next_change=changes, rest=np.array(same.rest)
        )
        contribution = ProgressWeight(full, executor, data.observations, changes)
    config = RealizationConfig(updates=updates)
    model = fit_route_executor(
        data,
        regions,
        (realization.mean, realization.scale, realization.step_scale),
        seed=seed,
        longest=adapter.action_limit,
        out=out / "checkpoints",
        config=config,
        contribution=contribution,
    )
    model.save(out / WEIGHTS, config, {})
    entry = {
        "schema": SCHEMA,
        "task": adapter.name,
        "trained_run": str(trained),
        "world_models_sha256": world_models_sha(manifest["abstraction"]),
        "weights": WEIGHTS,
        "weighted": weighted,
        "seed": seed,
        "updates": updates,
        "same_updates": same_updates if weighted else None,
        "code": code_revision(),
    }
    write_json(out / "manifest.json", entry)
    return entry


def load_route_executor(directory: Path, abstraction_entry: dict) -> RouteExecutor:
    """The route executor saved in `directory`, checked against the abstract world
    model the planner's routes come from."""
    entry = json.loads((directory / "manifest.json").read_text())
    if entry.get("schema") != SCHEMA:
        raise ValueError(f"Expected a route executor in {directory}")
    if entry["world_models_sha256"] != world_models_sha(abstraction_entry):
        raise ValueError(
            "The route executor was trained on a different abstract world model"
        )
    return RouteExecutor.load(directory / entry["weights"])
