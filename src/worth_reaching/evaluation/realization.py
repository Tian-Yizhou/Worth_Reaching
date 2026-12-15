"""Train and keep the realization model and tracker of a run that realizes subgoals.

The realization model generates keyframes in the state space from the current state to
a region of the abstract world model (`models/realization.py`); its regions are the
abstract encodings of archive states, so it is tied to one abstract world model. The
tracker moves toward a state at most a few steps ahead and depends on the archive only.
Both are saved beside an entry, so another run on the same abstract world model can
reuse them.

In Scene, realizing proposed regions and following the trajectory reached them at the
end of the duration 0.33 of the time, against 0.20 for the region executor; for the
real future of a restored state, 0.65 against 0.32 for the original executor pursuing
that exact state (results/realization.ElY7yD).
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from worth_reaching.data.trajectory_windows import ContinuousTrajectories
from worth_reaching.evaluation.abstraction import world_models_sha
from worth_reaching.models.continuous_completion import LearnedCompletion
from worth_reaching.models.realization import (
    Realization,
    RealizationConfig,
    Tracker,
    TrackerConfig,
    fit_realization,
    fit_tracker,
    tracker_from_weights,
    tracker_weights,
)
from worth_reaching.models.training import load_weights, save_weights
from worth_reaching.planning.realization import RealizationPursuit

REALIZATION = "realization.pt"
TRACKER = "tracker.pt"
ENTRY = "realizer.json"


@dataclass(frozen=True, slots=True)
class RealizeConfig:
    realization: RealizationConfig = field(default_factory=RealizationConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    replan: int | None = 16
    """Generate the trajectory again from the current state every this many steps."""
    source: Path | None = None
    """A directory holding a realizer trained on the same abstract world model, to
    reuse instead of training one."""
    route: Path | None = None
    """A route executor saved by `wr scene-route-executor`, for arms that follow the
    chosen subgoal's whole route."""

    def __post_init__(self) -> None:
        if self.replan is not None and self.replan < 1:
            raise ValueError("Replan after at least one step, or never (None)")


def fit_realizer(
    archive: ContinuousTrajectories,
    abstract: LearnedCompletion,
    config: RealizeConfig,
    *,
    seed: int,
    out: Path,
) -> tuple[Realization, Tracker]:
    """The realization model on the abstract encodings of `archive`, and the tracker."""
    regions = abstract.encode_observations(archive.observations)
    realization = fit_realization(
        archive, regions, config.realization, seed=seed, out=out / "realization"
    )
    tracker = fit_tracker(archive, config.tracker, seed=seed, out=out / "tracker")
    return realization, tracker


def save_realizer(
    out: Path,
    realization: Realization,
    tracker: Tracker,
    config: RealizeConfig,
    abstraction_entry: dict,
) -> dict:
    """Save both models beside their manifest entry, so they can be reused."""
    out.mkdir(parents=True, exist_ok=True)
    save_weights(out / REALIZATION, realization.weights)
    save_weights(out / TRACKER, tracker_weights(tracker))
    entry = json.loads(
        json.dumps(
            {
                "realization": asdict(realization.config),
                "tracker": asdict(tracker.config),
                "replan": config.replan,
                "world_models_sha256": world_models_sha(abstraction_entry),
                "run": str(out),
            },
            default=str,
        )
    )
    (out / ENTRY).write_text(json.dumps(entry, indent=2) + "\n")
    return entry


def realizer_entry(directory: Path) -> dict:
    """The manifest entry saved beside a realizer."""
    return json.loads((directory / ENTRY).read_text())


def earlier_realizer(source: Path | None, wanted: bool) -> dict | None:
    """The realizer of the run whose values are reused; refuses to mix runs with and
    without one."""
    if source is None:
        return None
    entry = json.loads((source / "manifest.json").read_text()).get("realizer")
    if (entry is None) == wanted:
        raise ValueError(f"Use --realize exactly when {source} has a realizer")
    return entry


def load_realizer(
    entry: dict,
    abstraction_entry: dict,
    full: LearnedCompletion,
    replan: int | None,
) -> RealizationPursuit:
    """The follower of `entry`, checked against the abstract world model; the goal is
    encoded by the `full` world model for the original executor."""
    if entry["world_models_sha256"] != world_models_sha(abstraction_entry):
        raise ValueError("The realizer was trained on a different abstract world model")
    run = Path(entry["run"])
    return RealizationPursuit(
        Realization.from_weights(load_weights(run / REALIZATION)),
        tracker_from_weights(load_weights(run / TRACKER)),
        _encoder(full),
        replan,
    )


@dataclass(frozen=True, slots=True)
class _encoder:
    """The full world model's encoding of one observation; picklable for workers."""

    model: LearnedCompletion

    def __call__(self, observation):
        return self.model.encode_observations(observation[None])[0]
