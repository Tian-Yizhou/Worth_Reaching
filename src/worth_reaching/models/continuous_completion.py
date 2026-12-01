"""Predict and sample masked continuous-control trajectories in latent space.

The observation encoder is trained first and then frozen for the predictor and the
flow. A `reconstruction` encoder reconstructs observations, so its latent distances
weigh every feature, whether or not it matters to the task: in Scene most of the
distance is the arm, which the success test ignores. A `predictive` encoder is trained
as in JEPA, to predict the encodings of masked future states from the encoded context
under a variance-covariance regularizer, and with outcome supervision: the probability
that a goal is reached within a budget is a learned function of the budget minus the
latent distance from the state to the goal, labeled with the task's own success test on
archive segments. States the success test cannot tell apart are pulled together, so
latent distance follows what decides success, with no hand-chosen features. A decoder
is then fitted on the frozen encoder for diagnostics.
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from torch import Tensor, nn

from worth_reaching.data.trajectory_windows import (
    CompletionContext,
    ContinuousTrajectories,
    MaskedBatch,
)
from worth_reaching.models import flow
from worth_reaching.models.codec import ObservationCodec, mlp, reconstruction
from worth_reaching.models.training import (
    PredictorStopping,
    RandomBatches,
    regression,
    restore_weights,
    stage_resume,
    stream_seed,
    tensor,
    train_stage,
    weights,
)

REPRESENTATIONS = ("reconstruction", "predictive")
LEGACY_RECIPE = {
    "representation": "reconstruction",
    "outcome_weight": 10.0,
    "variance_weight": 1.0,
    "outcome_pairs": 200_000,
}
"""Settings of runs saved before the encoder could be predictive."""


@dataclass(frozen=True, slots=True)
class CompletionConfig:
    seed: int = 7
    windows: int = 16000
    history: int = 4
    queries: int = 8
    max_horizon: int = 1000
    batch_size: int = 128
    width: int = 128
    latent_size: int = 16
    codec_updates: int = 500
    predictor_updates: int = 1200
    flow_updates: int = 700
    flow_width: int = 128
    flow_batch_size: int = 64
    candidates: int = 4
    predictor_stopping: PredictorStopping = PredictorStopping()
    learning_rate: float = 0.001
    representation: str = "reconstruction"
    """How the encoder is trained: `reconstruction` or `predictive` (see the module)."""
    outcome_weight: float = 10.0
    """Weight of outcome supervision in the predictive encoder's loss. On a toy archive
    with one decisive and one irrelevant feature, the irrelevant feature's share of
    latent distance fell from 1.9 times the decisive one (reconstruction) to 1.35, 0.46
    and 0.26 at weights 1, 5 and 20."""
    variance_weight: float = 1.0
    """Weight of the variance-covariance regularizer in the predictive encoder's loss."""
    outcome_pairs: int = 200_000
    """Archive segments labeled with the success test for outcome supervision."""
    max_action_budget: ClassVar[int | None] = None

    def __post_init__(self) -> None:
        if (
            not 0 <= self.seed < 2**32
            or min(
                self.windows,
                self.history,
                self.queries,
                self.batch_size,
                self.width,
                self.latent_size,
                self.codec_updates,
                self.predictor_updates,
                self.flow_updates,
                self.flow_width,
                self.flow_batch_size,
                self.candidates,
                self.outcome_pairs,
            )
            < 1
            or self.representation not in REPRESENTATIONS
            or not min(self.outcome_weight, self.variance_weight) >= 0
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
            or self.max_horizon <= self.queries
            or (
                self.max_action_budget is not None
                and self.max_action_budget < self.max_horizon
            )
        ):
            raise ValueError(
                "Use positive completion dimensions, a horizon longer than the query "
                "count, a known representation and non-negative loss weights"
            )


@dataclass(frozen=True, slots=True)
class BudgetedCompletionConfig(CompletionConfig):
    max_action_budget: int | None = None


class LatentTrajectory(nn.Module):
    def __init__(self, input_size: int, config: CompletionConfig):
        super().__init__()
        self.queries = config.queries
        self.latent_size = config.latent_size
        self.net = mlp(
            input_size, config.width, self.queries * self.latent_size, layers=3
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features).reshape(-1, self.queries, self.latent_size)


def _features(
    encode: Callable[[Tensor], Tensor],
    observations: Tensor,
    actions: Tensor,
    present: Tensor,
    goal: Tensor,
    remaining: Tensor,
    offsets: Tensor,
    config: CompletionConfig,
) -> Tensor:
    """Predictor inputs from normalized observations and goals."""
    present = present.bool()
    history = encode(observations).masked_fill(~present[..., None], 0)
    actions = actions.masked_fill(~present[..., None], 0)
    return torch.cat(
        (
            history.flatten(1),
            actions.flatten(1),
            present.float(),
            encode(goal),
            observations[:, -1, :2],
            goal[:, :2],
            remaining[:, None] / (config.max_action_budget or config.max_horizon),
            offsets / config.max_horizon,
        ),
        dim=-1,
    )


def _context_tensors(context: CompletionContext, mean, scale) -> tuple[Tensor, ...]:
    return (
        tensor((context.observations - mean) / scale),
        tensor(context.incoming_actions),
        torch.as_tensor(context.present),
        tensor((context.goal - mean) / scale),
        tensor(context.remaining),
        tensor(context.offsets),
    )


@torch.no_grad()
def public_features(
    codec: ObservationCodec,
    context: CompletionContext,
    mean: np.ndarray,
    scale: np.ndarray,
    config: CompletionConfig,
) -> Tensor:
    return _features(codec.encode, *_context_tensors(context, mean, scale), config)


def _flow_condition(features: Tensor, forecast: Tensor) -> Tensor:
    return torch.cat((features, forecast.flatten(1)), dim=-1)


@dataclass(frozen=True, slots=True)
class LearnedCompletion:
    config: CompletionConfig
    codec: ObservationCodec
    predictor: LatentTrajectory
    flow: flow.RouteFlow
    mean: np.ndarray
    scale: np.ndarray
    flow_scale: Tensor

    @classmethod
    def from_weights(
        cls, config: CompletionConfig, values: dict
    ) -> "LearnedCompletion":
        mean, scale = values["mean"], values["scale"]
        flow_scale = tensor(values["flow_scale"])
        if (
            mean.ndim != 1
            or scale.shape != mean.shape
            or not np.isfinite(mean).all()
            or not (np.isfinite(scale) & (scale > 0)).all()
            or flow_scale.shape != (config.latent_size,)
            or not bool((torch.isfinite(flow_scale) & (flow_scale > 0)).all())
        ):
            raise ValueError("Invalid completion normalization or latent scale")
        codec = ObservationCodec(config.width, config.latent_size, mean.size)
        predictor = LatentTrajectory(
            values["predictor"]["net.0.weight"].shape[1], config
        )
        restore_weights(codec, values["codec"])
        restore_weights(predictor, values["predictor"])
        generator = flow.load_parameters(
            config.queries * config.latent_size, values["flow"]
        )
        return cls(config, codec, predictor, generator, mean, scale, flow_scale)

    @property
    def weights(self) -> dict:
        return {
            "codec": weights(self.codec),
            "predictor": weights(self.predictor),
            "flow": weights(self.flow),
        }

    @torch.no_grad()
    def forecast(self, context: CompletionContext) -> tuple[Tensor, Tensor]:
        features = public_features(
            self.codec, context, self.mean, self.scale, self.config
        )
        return features, self.predictor(features)

    @torch.no_grad()
    def encode_observations(
        self, observations: np.ndarray, chunk: int = 65536
    ) -> np.ndarray:
        """Frozen encodings of raw observations, row by row."""
        normalized = (observations - self.mean) / self.scale
        return np.concatenate(
            [
                self.codec.encode(tensor(normalized[begin : begin + chunk])).numpy()
                for begin in range(0, len(normalized), chunk)
            ]
        ).astype(np.float32)

    @torch.no_grad()
    def decode(self, latent: Tensor) -> np.ndarray:
        return self.codec.decode(latent).numpy() * self.scale + self.mean

    def propose(
        self, context: CompletionContext, seed: int, *, candidates: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        features, forecast = self.forecast(context)
        routes = self._sample(features, forecast, seed, candidates=candidates)
        return routes.numpy(), self.decode(routes)

    def _sample(
        self,
        features: Tensor,
        forecast: Tensor,
        seed: int,
        *,
        candidates: int | None = None,
    ) -> Tensor:
        return flow.sample(
            self.flow,
            forecast,
            _flow_condition(features, forecast),
            self.flow_scale,
            seed,
            candidates=self.config.candidates if candidates is None else candidates,
            steps=12,
        )

    @torch.no_grad()
    def validate(
        self, batch: MaskedBatch, *, compare_xy: bool = True
    ) -> dict[str, float]:
        features, forecast = self.forecast(batch.context)
        target = self.codec.encode(tensor((batch.targets - self.mean) / self.scale))
        reconstructed = self.decode(target)
        metrics = {
            "normalized_reconstruction_mse": float(
                np.mean(np.square((reconstructed - batch.targets) / self.scale))
            ),
            "latent_prediction_mse": float((forecast - target).square().mean()),
        }
        if not compare_xy:
            return {
                **metrics,
                "normalized_prediction_mse": float(
                    np.mean(
                        np.square((self.decode(forecast) - batch.targets) / self.scale)
                    )
                ),
            }
        replay_xy = batch.targets[..., :2]
        samples = self._sample(
            features,
            forecast,
            stream_seed(self.config.seed, 802),
        )
        sampled_errors = np.linalg.norm(
            self.decode(samples)[..., :2] - replay_xy[:, None], axis=-1
        ).mean(axis=-1)
        start = batch.context.observations[:, -1, None, :2]
        span = np.minimum(batch.context.remaining, self.config.max_horizon)
        fraction = batch.context.offsets / span[:, None]
        interpolated = start + fraction[..., None] * (
            batch.context.goal[:, None, :2] - start
        )
        return {
            **metrics,
            "reconstructed_xy_mean_error": float(
                np.linalg.norm(reconstructed[..., :2] - replay_xy, axis=-1).mean()
            ),
            "decoded_xy_mean_error": float(
                np.linalg.norm(
                    self.decode(forecast)[..., :2] - replay_xy, axis=-1
                ).mean()
            ),
            "sampled_xy_mean_error": float(sampled_errors.mean()),
            "best_sampled_route_xy_mean_error": float(
                sampled_errors.min(axis=1).mean()
            ),
            "linear_xy_mean_error": float(
                np.linalg.norm(interpolated - replay_xy, axis=-1).mean()
            ),
        }


Reached = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""Vectorized task success test on observations and goals."""


@dataclass(frozen=True, slots=True)
class Outcomes:
    """Archive segments labeled by whether the goal was reached within the budget."""

    states: np.ndarray
    goals: np.ndarray
    budgets: np.ndarray
    reached: np.ndarray


def label_outcomes(
    archive: ContinuousTrajectories,
    reached: Reached,
    size: int,
    *,
    max_budget: int,
    rng: np.random.Generator,
    random_goal_share: float = 0.2,
    chunk: int = 512,
) -> Outcomes:
    """Goals up to twice the budget ahead in the same episode, or from anywhere, so
    that both outcomes occur; reached means the success test held within the budget."""
    begins = archive.ends - archive.episode_lengths
    episodes = rng.choice(np.flatnonzero(archive.episode_lengths >= 1), size=size)
    starts = rng.integers(begins[episodes], archive.ends[episodes])
    available = archive.ends[episodes] - starts
    budgets = rng.integers(1, max_budget + 1, size=size)
    goals = starts + rng.integers(1, np.minimum(available, 2 * budgets) + 1)
    other = rng.random(size) < random_goal_share
    goals = np.where(other, rng.integers(len(archive.observations), size=size), goals)
    horizon = np.minimum(budgets, available)
    observations, hit = archive.observations, np.zeros(size, dtype=bool)
    for begin in range(0, size, chunk):
        part = slice(begin, begin + chunk)
        steps = int(horizon[part].max())
        offsets = np.arange(1, steps + 1)
        inside = offsets <= horizon[part, None]
        rows = np.where(inside, starts[part, None] + offsets, starts[part, None])
        found = reached(
            observations[rows].reshape(-1, observations.shape[-1]),
            np.repeat(observations[goals[part]], steps, axis=0),
        ).reshape(len(rows), steps)
        hit[part] = (found & inside).any(axis=1)
    return Outcomes(
        observations[starts], observations[goals], budgets.astype(np.float32), hit
    )


class PredictiveEncoder(nn.Module):
    """Trains an encoder by latent prediction and outcome supervision."""

    def __init__(self, encoder: nn.Module, feature_size: int, config):
        super().__init__()
        self.encoder, self.config = encoder, config
        self.target = deepcopy(encoder).requires_grad_(False)
        self.predictor = LatentTrajectory(feature_size, config)
        self.budget = mlp(1, 64, 1, layers=1)

    @torch.no_grad()
    def update_target(self, tau: float = 0.005) -> None:
        for target, online in zip(
            self.target.parameters(), self.encoder.parameters(), strict=True
        ):
            target.lerp_(online, tau)

    def reach_logit(self, states: Tensor, goals: Tensor, budgets: Tensor) -> Tensor:
        """Logit of reaching the goal within the budget: a function of the budget
        minus the latent distance, so the geometry carries reachability."""
        encode = self.encoder
        distance = (encode(states) - encode(goals)).square().sum(-1).add(1e-6).sqrt()
        budget = budgets[:, None] / (
            self.config.max_action_budget or self.config.max_horizon
        )
        return self.budget(budget)[:, 0] - distance


def _variance_covariance(latents: Tensor) -> Tensor:
    centered = latents - latents.mean(0)
    std = centered.square().mean(0).add(1e-4).sqrt()
    covariance = centered.T @ centered / max(len(latents) - 1, 1)
    off = covariance - torch.diag(torch.diag(covariance))
    return torch.relu(1 - std).mean() + off.square().sum() / latents.shape[-1]


def _rows(value: Tensor, rows: int) -> Tensor:
    """A batch-level loss as per-row errors whose mean square is the loss."""
    return value.add(1e-8).sqrt().expand(rows)


def predictive_loss(model: PredictiveEncoder, batch):
    *context, targets, states, goals, budgets, reached = batch
    config = model.config
    model.update_target()
    features = _features(model.encoder, *context, config)
    with torch.no_grad():
        encoded = model.target(targets)
    rows = len(targets)
    online = model.encoder(targets.flatten(0, 1))
    regularizer = _variance_covariance(online)
    logits = model.reach_logit(states, goals, budgets)
    outcome = nn.functional.binary_cross_entropy_with_logits(
        logits, reached, reduction="none"
    )
    return (
        (model.predictor(features) - encoded, None),
        (_rows(config.variance_weight * regularizer, rows), None),
        ((config.outcome_weight * outcome).add(1e-8).sqrt(), None),
    )


@dataclass(frozen=True)
class PredictiveBatches:
    windows: tuple[Tensor, ...]
    outcomes: tuple[Tensor, ...]
    batch_size: int
    seed: tuple[int, ...]

    def __call__(self, step: int):
        rng = np.random.default_rng([*self.seed, step])
        rows = rng.integers(len(self.windows[0]), size=self.batch_size)
        pairs = rng.integers(len(self.outcomes[0]), size=self.batch_size)
        return (
            *(value[rows] for value in self.windows),
            *(value[pairs] for value in self.outcomes),
        )


def _fit_codec(training, outcomes, mean, scale, config, out, resume):
    targets = tensor((training.targets - mean) / scale)
    observations = targets.flatten(0, 1)
    torch.manual_seed(stream_seed(config.seed, 601))
    codec = ObservationCodec(config.width, config.latent_size, observations.shape[-1])
    batches = RandomBatches((observations,), config.batch_size, (config.seed, 601))
    if config.representation == "reconstruction":
        return train_stage(
            codec,
            batches,
            reconstruction,
            steps=config.codec_updates,
            learning_rate=config.learning_rate,
            out=out / "codec",
            resume=stage_resume(resume, "codec"),
        )
    if outcomes is None:
        raise ValueError("A predictive encoder needs outcomes labeled by success")
    windows = (*_context_tensors(training.context, mean, scale), targets)
    feature_size = _features(
        codec.encode, *(value[:1] for value in windows[:-1]), config
    ).shape[-1]
    trained = train_stage(
        PredictiveEncoder(codec.encoder, feature_size, config),
        PredictiveBatches(
            windows,
            (
                tensor((outcomes.states - mean) / scale),
                tensor((outcomes.goals - mean) / scale),
                tensor(outcomes.budgets),
                tensor(outcomes.reached),
            ),
            config.batch_size,
            (config.seed, 603),
        ),
        predictive_loss,
        steps=config.codec_updates,
        learning_rate=config.learning_rate,
        out=out / "encoder",
        resume=stage_resume(resume, "encoder"),
    )
    codec.encoder = trained.encoder.requires_grad_(False)
    with torch.no_grad():
        encoded = codec.encode(observations)
    # The decoder is fitted alone on the frozen encodings, for diagnostics.
    codec.decoder = train_stage(
        codec.decoder,
        RandomBatches((encoded, observations), config.batch_size, (config.seed, 601)),
        regression,
        steps=config.codec_updates,
        learning_rate=config.learning_rate,
        out=out / "codec",
        resume=stage_resume(resume, "codec"),
    )
    return codec.requires_grad_(False).eval()


def fit(
    training: MaskedBatch,
    validation: MaskedBatch,
    mean: np.ndarray,
    scale: np.ndarray,
    config: CompletionConfig,
    out: Path,
    resume: Path | None = None,
    outcomes: Outcomes | None = None,
) -> LearnedCompletion:
    """Train the encoder, then the predictor and the flow on its frozen encodings.

    A predictive encoder needs `outcomes`, archive segments labeled with the task's
    success test (`label_outcomes`)."""
    targets = tensor((training.targets - mean) / scale)
    codec = _fit_codec(training, outcomes, mean, scale, config, out, resume)
    features = public_features(codec, training.context, mean, scale, config)
    validation_features = public_features(
        codec, validation.context, mean, scale, config
    )
    with torch.no_grad():
        encoded_targets = codec.encode(targets)
        validation_targets = codec.encode(tensor((validation.targets - mean) / scale))
    torch.manual_seed(stream_seed(config.seed, 602))
    predictor = train_stage(
        LatentTrajectory(features.shape[-1], config),
        RandomBatches(
            (features, encoded_targets), config.batch_size, (config.seed, 602)
        ),
        regression,
        steps=config.predictor_updates,
        learning_rate=config.learning_rate,
        out=out / "predictor",
        resume=stage_resume(resume, "predictor"),
        validation=(validation_features, validation_targets),
        stopping=config.predictor_stopping,
    )
    with torch.no_grad():
        forecast = predictor(features)
    generator, flow_scale = flow.fit(
        _flow_condition(features, forecast),
        encoded_targets - forecast,
        seed=config.seed,
        updates=config.flow_updates,
        learning_rate=config.learning_rate,
        width=config.flow_width,
        batch_size=config.flow_batch_size,
        out=out / "flow",
        resume=stage_resume(resume, "flow"),
    )
    return LearnedCompletion(
        config, codec, predictor, generator, mean, scale, flow_scale
    )
