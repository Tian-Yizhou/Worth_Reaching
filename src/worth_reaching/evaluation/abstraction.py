"""Train and keep the abstract world model and the path model of a two-module run.

The full world model and the latent-goal executor of an earlier run are kept. Two
models are added:

- the abstract world model: an encoder trained by JEPA prediction, outcome supervision
  and invariance between states the success test cannot tell apart, with its predictor
  and flow. Its latent holds subgoals, the terminal goal and the value's inputs, and
  its flow proposes the candidate subgoals;
- the path model: the full encoder, frozen, with a new predictor and flow that read
  the goal through the abstract encoder. It generates the path the executor follows to
  a chosen subgoal (`planning/paths.py`).

A region executor replaces the path model: a latent-goal GCIVL whose goals are abstract
encodings, trained with success by the task's test. A goal is then a region, every
state the test cannot tell apart from it, and the executor chooses its own way there.
In Scene, after 150,000 updates it reached proposed regions twice as often as an
executor given full encodings (results/region-executor.Sk1dCs).
"""

import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from worth_reaching.data.trajectory_windows import ContinuousTrajectories, MaskedBatch
from worth_reaching.models.continuous_completion import (
    LearnedCompletion,
    PredictorStopping,
    Reached,
    fit,
    label_equivalents,
    label_outcomes,
)
from worth_reaching.models.gcivl import GCIVL, GCIVLConfig, fit_gcivl
from worth_reaching.models.training import (
    load_weights,
    restore_weights,
    save_weights,
    weights,
)

WORLD_MODELS = "world-models.pt"
REGION_EXECUTOR = "region-executor.pt"
REGION_ENTRY = "region-executor.json"


@dataclass(frozen=True, slots=True)
class AbstractConfig:
    invariance_weight: float = 10.0
    """Weight of the invariance term; in Scene, 10 brought states the success test
    cannot tell apart to 0.06 of the distance of states it can."""
    outcome_pairs: int = 2_000_000
    """Labeled outcome pairs; 200,000 were overfitted in 20,000 updates."""
    equivalent_draws: int = 2_000_000
    """Same-episode pairs drawn to find those the success test cannot tell apart."""
    across_draws: int = 20_000_000
    """Pairs of any two archive states drawn for the same; in Scene about 0.3% pass,
    and most of those differ in the cube's orientation, which no same-episode pair
    does (results/region-planner.uXO1OP)."""

    def __post_init__(self) -> None:
        if (
            not self.invariance_weight > 0
            or min(self.outcome_pairs, self.equivalent_draws) < 1
            or self.across_draws < 0
        ):
            raise ValueError("Use a positive invariance weight and pair counts")


def fit_abstraction(
    full: LearnedCompletion,
    windows: MaskedBatch,
    heldout: MaskedBatch,
    archive: ContinuousTrajectories,
    reached: Reached,
    max_budget: int,
    config: AbstractConfig,
    out: Path,
) -> tuple[LearnedCompletion, LearnedCompletion]:
    """The abstract world model and the path model, on the full model's windows and
    normalization."""
    if full.config.backbone != "transformer":
        raise ValueError("The path model reads goal latents: use the transformer")
    seed = full.config.seed
    settings = replace(
        full.config,
        representation="predictive",
        invariance_weight=config.invariance_weight,
        outcome_pairs=config.outcome_pairs,
    )
    outcomes = label_outcomes(
        archive,
        reached,
        settings.outcome_pairs,
        max_budget=max_budget,
        rng=np.random.default_rng([seed, 804]),
    )
    equivalents = label_equivalents(
        archive,
        reached,
        config.equivalent_draws,
        rng=np.random.default_rng([seed, 805]),
        across=config.across_draws,
    )
    if not len(equivalents[0]):
        raise ValueError("No two states of an episode pass the success test together")
    abstract = fit(
        windows,
        heldout,
        full.mean,
        full.scale,
        settings,
        out / "abstract",
        outcomes=outcomes,
        equivalents=equivalents,
    )
    path = fit(
        windows,
        heldout,
        full.mean,
        full.scale,
        full.config,
        out / "path",
        codec=full.codec,
        goal_codec=abstract.codec,
    )
    return abstract, path


def save_abstraction(
    out: Path, abstract: LearnedCompletion, path: LearnedCompletion, config
) -> dict:
    """Save both models; returns the manifest entry that restores them."""
    save_weights(
        out / WORLD_MODELS,
        {
            "abstract": {
                **abstract.weights,
                "mean": abstract.mean,
                "scale": abstract.scale,
                "flow_scale": abstract.flow_scale.numpy(),
            },
            "path": {
                **path.weights,
                "mean": path.mean,
                "scale": path.scale,
                "flow_scale": path.flow_scale.numpy(),
            },
        },
    )
    return json.loads(
        json.dumps(
            {
                "config": asdict(config),
                "abstract": asdict(abstract.config),
                "path": asdict(path.config),
                "run": str(out),
                "weights": WORLD_MODELS,
            }
        )
    )


def _config(cls, settings: dict):
    settings = dict(settings)
    if settings.get("predictor_stopping") is not None:
        settings["predictor_stopping"] = PredictorStopping(
            **settings["predictor_stopping"]
        )
    return cls(**settings)


def earlier_abstraction(source: Path | None, wanted: bool) -> dict | None:
    """The manifest entry of the run whose values are reused, if it has two modules;
    refuses to mix one-module and two-module runs."""
    if source is None:
        return None
    entry = json.loads((source / "manifest.json").read_text()).get("abstraction")
    if (entry is None) == wanted:
        raise ValueError(
            f"Use --abstract exactly when {source} has an abstract world model"
        )
    return entry


def load_abstraction(
    entry: dict, full: LearnedCompletion
) -> tuple[LearnedCompletion, LearnedCompletion]:
    """The abstract world model and the path model of a two-module run."""
    values = load_weights(Path(entry["run"]) / entry["weights"])
    cls = type(full.config)
    abstract = LearnedCompletion.from_weights(
        _config(cls, entry["abstract"]), values["abstract"]
    )
    path = LearnedCompletion.from_weights(_config(cls, entry["path"]), values["path"])
    return abstract, path


@dataclass(frozen=True, slots=True)
class RegionExecutorConfig:
    updates: int = 1_000_000
    """GCIVL updates; the rest of the recipe is the full executor's."""
    source: Path | None = None
    """A directory holding a region executor trained on the same abstract world
    model, to reuse instead of training one."""

    def __post_init__(self) -> None:
        if self.updates < 1:
            raise ValueError("Use a positive number of updates")


def world_models_sha(entry: dict) -> str:
    return sha256((Path(entry["run"]) / entry["weights"]).read_bytes()).hexdigest()


def fit_region_executor(
    archive: ContinuousTrajectories,
    abstract: LearnedCompletion,
    config: GCIVLConfig,
    reached: Reached,
    *,
    seed: int,
    out: Path,
) -> GCIVL:
    """A latent-goal executor whose goals are abstract encodings of archive states,
    rewarded when the task's test holds between the state and the goal state."""
    if config.success != "task":
        raise ValueError("A region executor is rewarded by the task's success test")
    return fit_gcivl(
        archive,
        archive.actions.shape[-1],
        config,
        seed=seed,
        out=out,
        goal_features=abstract.encode_observations(archive.observations),
        reached=reached,
    )


def save_region_executor(
    out: Path, executor: GCIVL, sizes: tuple[int, int, int], abstraction_entry: dict
) -> dict:
    """Save the executor beside its manifest entry, so it can be reused elsewhere.
    `sizes` are its observation, goal and action sizes."""
    out.mkdir(parents=True, exist_ok=True)
    save_weights(out / REGION_EXECUTOR, {"executor": weights(executor)})
    entry = json.loads(
        json.dumps(
            {
                "config": asdict(executor.config),
                "observation_size": sizes[0],
                "goal_size": sizes[1],
                "action_size": sizes[2],
                "world_models_sha256": world_models_sha(abstraction_entry),
                "run": str(out),
                "weights": REGION_EXECUTOR,
            }
        )
    )
    (out / REGION_ENTRY).write_text(json.dumps(entry, indent=2) + "\n")
    return entry


def earlier_region_executor(source: Path | None, wanted: bool) -> dict | None:
    """The region executor of the run whose values are reused; refuses to mix runs
    with and without one."""
    if source is None:
        return None
    entry = json.loads((source / "manifest.json").read_text()).get("region_executor")
    if (entry is None) == wanted:
        raise ValueError(
            f"Use --region-executor exactly when {source} has a region executor"
        )
    return entry


def load_region_executor(entry: dict, abstraction_entry: dict) -> GCIVL:
    """The region executor of `entry`, checked against the abstract world model."""
    if entry["world_models_sha256"] != world_models_sha(abstraction_entry):
        raise ValueError(
            "The region executor was trained on a different abstract world model"
        )
    executor = GCIVL(
        entry["observation_size"],
        entry["goal_size"],
        entry["action_size"],
        GCIVLConfig(**entry["config"]),
    )
    restore_weights(
        executor, load_weights(Path(entry["run"]) / entry["weights"])["executor"]
    )
    return executor.eval()


def region_entry(directory: Path) -> dict:
    """The manifest entry saved beside a region executor."""
    return json.loads((directory / REGION_ENTRY).read_text())
