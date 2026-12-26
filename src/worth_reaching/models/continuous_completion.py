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

Outcome supervision alone does not pull such states all the way together: it only asks
that reachable pairs lie within a budget-dependent distance, and over training the
encoder fills that margin with what the success test ignores (in Scene, the arm). With
`invariance_weight`, the third term of VICReg is added: two states of one episode that
the success test cannot tell apart are two views of one thing, and their squared latent
distance is penalized. This trains the abstract encoder, the latent of subgoals and
values.

A completion with a `goal_codec` reads its goal through that frozen encoder instead of
its own: the path model generates latents of its own (full) encoder toward a goal given
as an abstract latent, so it can be asked for a path to a subgoal that exists only in
the abstract latent (`route`).

`backbone = "transformer"` replaces the MLPs with Transformers on tokenized
observations (`models/transformer.py`): a token encoder pooled into latent slots, with
masked latent prediction (context tokens dropped from the online encoder's input), a
causal sequence predictor, and a DiT velocity field for the residual flow. Its
predictor reads no raw observation features, only latents, actions, budget and offsets.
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
from worth_reaching.models.transformer import (
    DiTVelocity,
    SequencePredictor,
    TokenEncoder,
    TransformerConfig,
)

REPRESENTATIONS = ("reconstruction", "predictive")
BACKBONES = ("mlp", "transformer")
LEGACY_RECIPE = {
    "representation": "reconstruction",
    "outcome_weight": 10.0,
    "variance_weight": 1.0,
    "outcome_pairs": 200_000,
    "invariance_weight": 0.0,
}
"""Settings of runs saved before the encoder could be predictive."""
LEGACY_COMPLETION = {"invariance_weight": 0.0}
"""Settings of runs saved before the abstract encoder."""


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
    invariance_weight: float = 0.0
    """Weight of the invariance term in the predictive encoder's loss: the squared
    latent distance between states of one episode that the success test cannot tell
    apart. In Scene, 10 cut their distance relative to pairs it can tell apart from 0.44
    to 0.06 at the same outcome AUC."""
    backbone: str = "mlp"
    """`mlp` (flat observations) or `transformer` (tokenized observations)."""
    tokenizer: str = ""
    """Registered tokenizer of the task's observations, for the transformer backbone."""
    transformer: TransformerConfig = TransformerConfig()
    encoder_horizon: int = 0
    """Longest offset the predictive encoder's latent prediction is trained on (its
    own windows); 0: `max_horizon`. The predictor and flow keep `max_horizon`."""
    max_action_budget: ClassVar[int | None] = None

    def __post_init__(self) -> None:
        if isinstance(self.transformer, dict):
            object.__setattr__(
                self, "transformer", TransformerConfig(**self.transformer)
            )
        if self.backbone not in BACKBONES or (
            self.backbone == "transformer"
            and (not self.tokenizer or self.latent_size % self.transformer.slots)
        ):
            raise ValueError(
                "Use a known backbone; the transformer needs a tokenizer and a latent "
                "size divisible by its slots"
            )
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
            or not min(
                self.outcome_weight, self.variance_weight, self.invariance_weight
            )
            >= 0
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
            or self.max_horizon <= self.queries
            or not (
                self.encoder_horizon == 0
                or self.queries < self.encoder_horizon <= self.max_horizon
            )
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


def reach_size(config: CompletionConfig) -> int:
    """Leading latent dims the outcome head's distance reads: the reach part's slots
    (`TransformerConfig.reach_slots`), else the whole latent."""
    slots = config.transformer.reach_slots if config.backbone == "transformer" else 0
    if not slots:
        return config.latent_size
    return config.latent_size // config.transformer.slots * slots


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


def make_codec(config: CompletionConfig, observation_size: int) -> ObservationCodec:
    codec = ObservationCodec(config.width, config.latent_size, observation_size)
    if config.backbone == "transformer":
        codec.encoder = TokenEncoder(
            config.tokenizer, config.latent_size, config.transformer
        )
    return codec


def make_predictor(
    feature_size: int, action_size: int, config: CompletionConfig, *, head=False
) -> nn.Module:
    """The predictor P, or with `head` the narrower JEPA head that trains E."""
    if config.backbone == "mlp":
        return LatentTrajectory(feature_size, config)
    predictor = SequencePredictor(
        config.latent_size,
        action_size,
        config.history,
        config.queries,
        config.transformer,
        depth=1 if head else None,
    )
    if predictor.feature_size != feature_size:
        raise ValueError("Predictor features do not match the sequence layout")
    return predictor


def make_flow(size: int, condition_size: int, config: CompletionConfig) -> nn.Module:
    if config.backbone == "mlp":
        return flow.RouteFlow(size, condition_size, config.flow_width)
    return DiTVelocity(size, condition_size, config.queries, config.transformer)


def observation_statistics(
    observations: np.ndarray, config: CompletionConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Standardization of flat observations; tokenizers that decode categorical codes
    read raw values."""
    size = observations.shape[-1]
    if config.backbone == "transformer":
        from worth_reaching.data.tokens import tokenizer

        if not tokenizer(config.tokenizer).standardize:
            return np.zeros(size, np.float32), np.ones(size, np.float32)
    flat = observations.reshape(-1, size)
    return flat.mean(0), flat.std(0) + 1e-6


def compute_device(rows: int, threshold: int = 4096) -> torch.device:
    """Use a GPU for large frozen-model passes when one is visible."""
    return torch.device(
        "cuda" if torch.cuda.is_available() and rows > threshold else "cpu"
    )


@torch.no_grad()
def _chunked(module: nn.Module, function, inputs: tuple[Tensor, ...], chunk: int):
    """Apply `function(*inputs)` in row chunks on the compute device, back on CPU."""
    device = compute_device(len(inputs[0]))
    module.to(device)
    try:
        return torch.cat(
            [
                function(*(v[begin : begin + chunk].to(device) for v in inputs)).cpu()
                for begin in range(0, len(inputs[0]), chunk)
            ]
        )
    finally:
        module.cpu()


def _features(
    encode: Callable[[Tensor], Tensor],
    observations: Tensor,
    actions: Tensor,
    present: Tensor,
    goal: Tensor,
    remaining: Tensor,
    offsets: Tensor,
    config: CompletionConfig,
    goal_encode: Callable[[Tensor], Tensor] | None = None,
    goal_latent: Tensor | None = None,
    horizon: int = 0,
) -> Tensor:
    """Predictor inputs from normalized observations and goals. The goal is encoded by
    `goal_encode` (default `encode`), or given directly as `goal_latent`. Offsets are
    fractions of `horizon` (default `max_horizon`)."""
    present = present.bool()
    history = encode(observations).masked_fill(~present[..., None], 0)
    actions = actions.masked_fill(~present[..., None], 0)
    encoded_goal = (
        goal_latent if goal_latent is not None else (goal_encode or encode)(goal)
    )
    if config.backbone == "transformer":
        # The layout `SequencePredictor.unpack` reads: latents, actions and budget only.
        return torch.cat(
            (
                history.flatten(1),
                actions.flatten(1),
                present.float(),
                encoded_goal,
                remaining[:, None] / (config.max_action_budget or config.max_horizon),
                offsets / (horizon or config.max_horizon),
            ),
            dim=-1,
        )
    if goal_latent is not None:
        raise ValueError("The MLP predictor reads goal observations")
    return torch.cat(
        (
            history.flatten(1),
            actions.flatten(1),
            present.float(),
            encoded_goal,
            observations[:, -1, :2],
            goal[:, :2],
            remaining[:, None] / (config.max_action_budget or config.max_horizon),
            offsets / (horizon or config.max_horizon),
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
    chunk: int = 512,
    goal_codec: ObservationCodec | None = None,
) -> Tensor:
    goal_encode = None if goal_codec is None else goal_codec.encode
    modules = codec if goal_codec is None else nn.ModuleList((codec, goal_codec))
    return _chunked(
        modules,
        lambda *values: _features(codec.encode, *values, config, goal_encode),
        _context_tensors(context, mean, scale),
        chunk,
    )


def _flow_condition(features: Tensor, forecast: Tensor) -> Tensor:
    return torch.cat((features, forecast.flatten(1)), dim=-1)


@dataclass(frozen=True, slots=True)
class FrozenEncoder:
    """Observation-only view of a completion checkpoint."""

    config: CompletionConfig
    codec: ObservationCodec
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def from_weights(cls, config: CompletionConfig, values: dict) -> "FrozenEncoder":
        mean, scale = values["mean"], values["scale"]
        if (
            mean.ndim != 1
            or scale.shape != mean.shape
            or not np.isfinite(mean).all()
            or not (np.isfinite(scale) & (scale > 0)).all()
        ):
            raise ValueError("Invalid completion normalization")
        codec = make_codec(config, mean.size)
        restore_weights(codec, values["codec"])
        return cls(config, codec, mean, scale)

    @torch.no_grad()
    def encode_observations(
        self, observations: np.ndarray, chunk: int = 2048
    ) -> np.ndarray:
        """Frozen encodings of raw observations, row by row."""
        normalized = tensor((observations - self.mean) / self.scale)
        return (
            _chunked(self.codec, self.codec.encode, (normalized,), chunk)
            .numpy()
            .astype(np.float32)
        )


@dataclass(frozen=True, slots=True)
class LearnedCompletion:
    config: CompletionConfig
    codec: ObservationCodec
    predictor: LatentTrajectory
    flow: flow.RouteFlow
    mean: np.ndarray
    scale: np.ndarray
    flow_scale: Tensor
    goal_codec: ObservationCodec | None = None
    """A frozen encoder that reads the goal instead of `codec`: the abstract encoder,
    for a path model."""
    reach: nn.Module | None = None
    """The predictive encoder's budget function `f(b)`: the logit of reaching a goal
    within `b` is `f(b) − ‖E(s) − E(g)‖`."""
    durations: nn.Module | None = None
    """For a completion of key changes (`models/key_changes.py`): the demonstrator's
    log actions from one region's anchor to the next."""

    @classmethod
    def from_weights(
        cls, config: CompletionConfig, values: dict
    ) -> "LearnedCompletion":
        encoder = FrozenEncoder.from_weights(config, values)
        codec, mean, scale = encoder.codec, encoder.mean, encoder.scale
        flow_scale = tensor(values["flow_scale"])
        if flow_scale.shape != (config.latent_size,) or not bool(
            (torch.isfinite(flow_scale) & (flow_scale > 0)).all()
        ):
            raise ValueError("Invalid completion latent scale")
        size = config.queries * config.latent_size
        if config.backbone == "mlp":
            predictor = LatentTrajectory(
                values["predictor"]["net.0.weight"].shape[1], config
            )
            generator = flow.load_parameters(size, values["flow"])
        else:
            actions = values["predictor"]["step.weight"].shape[1] - config.latent_size
            predictor = make_predictor(
                SequencePredictor(
                    config.latent_size,
                    actions,
                    config.history,
                    config.queries,
                    config.transformer,
                ).feature_size,
                actions,
                config,
            )
            features = values["flow"]["context.0.weight"].shape[1]
            generator = make_flow(size, features + size, config)
            restore_weights(generator, values["flow"])
        restore_weights(predictor, values["predictor"])
        goal_codec = reach = None
        if "goal_codec" in values:
            goal_codec = (
                restore_weights(make_codec(config, mean.size), values["goal_codec"])
                .requires_grad_(False)
                .eval()
            )
        if "reach" in values:
            reach = restore_weights(make_reach(), values["reach"]).requires_grad_(False)
        durations = None
        if "durations" in values:
            from worth_reaching.models.key_changes import Durations

            durations = restore_weights(
                Durations(config.latent_size), values["durations"]
            ).requires_grad_(False)
        return cls(
            config,
            codec,
            predictor,
            generator,
            mean,
            scale,
            flow_scale,
            goal_codec,
            reach,
            durations,
        )

    @property
    def weights(self) -> dict:
        saved = {
            "codec": weights(self.codec),
            "predictor": weights(self.predictor),
            "flow": weights(self.flow),
        }
        if self.goal_codec is not None:
            saved["goal_codec"] = weights(self.goal_codec)
        if self.reach is not None:
            saved["reach"] = weights(self.reach)
        if self.durations is not None:
            saved["durations"] = weights(self.durations)
        return saved

    @torch.no_grad()
    def forecast(self, context: CompletionContext) -> tuple[Tensor, Tensor]:
        features = public_features(
            self.codec,
            context,
            self.mean,
            self.scale,
            self.config,
            goal_codec=self.goal_codec,
        )
        return features, self.predictor(features)

    @torch.no_grad()
    def route(
        self, context: CompletionContext, goal: np.ndarray, seed: int, samples: int = 1
    ) -> np.ndarray:
        """Sampled latent paths, shape (samples, queries, latent), toward a goal given
        as a latent of `goal_codec`; the context's goal observation is ignored."""
        tensors = _context_tensors(context, self.mean, self.scale)
        features = _features(
            self.codec.encode,
            *tensors,
            self.config,
            goal_latent=tensor(np.asarray(goal, np.float32)[None]),
        )
        forecast = self.predictor(features)
        return self._sample(features, forecast, seed, candidates=samples).numpy()[0]

    @torch.no_grad()
    def arrival(
        self, states: np.ndarray, goal: np.ndarray, budget: float
    ) -> np.ndarray:
        """The probability, by the encoder's own outcome head, that each encoded state
        reaches `goal` within `budget` actions."""
        if self.reach is None:
            raise ValueError("This completion kept no outcome head")
        size = reach_size(self.config)
        distance = np.linalg.norm(
            np.asarray(states)[..., :size] - np.asarray(goal)[..., :size], axis=-1
        )
        scale = self.config.max_action_budget or self.config.max_horizon
        bias = float(self.reach(tensor([[budget / scale]]))[0, 0])
        return 1 / (1 + np.exp(distance - bias))

    @torch.no_grad()
    def hop_durations(self, origins: np.ndarray, changes: np.ndarray) -> np.ndarray:
        """Actions (at least 1) the demonstrator takes from each origin's region to
        each change, by the duration model."""
        if self.durations is None:
            raise ValueError("This completion has no duration model")
        log = self.durations(
            tensor(np.asarray(origins, np.float32)),
            tensor(np.asarray(changes, np.float32)),
        )
        return np.maximum(np.rint(np.exp(log.numpy())), 1).astype(np.int64)

    def encode_observations(
        self, observations: np.ndarray, chunk: int = 2048
    ) -> np.ndarray:
        return FrozenEncoder(
            self.config, self.codec, self.mean, self.scale
        ).encode_observations(observations, chunk)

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


def make_reach() -> nn.Module:
    """The budget function of the outcome head."""
    return mlp(1, 64, 1, layers=1)


def label_equivalents(
    archive: ContinuousTrajectories,
    reached: Reached,
    draws: int,
    *,
    rng: np.random.Generator,
    across: int = 0,
    chunk: int = 65536,
) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of distinct states that the success test cannot tell apart, each the
    other's goal: from `draws` random same-episode pairs and `across` random pairs of
    any two archive states.

    Within an episode, what the test ignores but rarely changes while it holds (in
    Scene, the cube's orientation) never differs between the two states; pairs across
    episodes make the invariance cover it. They are capped at the number found within
    episodes."""
    lengths = archive.episode_lengths
    begins = archive.ends - lengths
    episodes = rng.choice(np.flatnonzero(lengths >= 1), size=draws)
    first = rng.integers(begins[episodes], archive.ends[episodes] + 1)
    second = rng.integers(begins[episodes], archive.ends[episodes] + 1)
    observations = archive.observations
    if across:
        first = np.concatenate((first, rng.integers(len(observations), size=across)))
        second = np.concatenate((second, rng.integers(len(observations), size=across)))
    keep = np.zeros(len(first), dtype=bool)
    for begin in range(0, len(first), chunk):
        part = slice(begin, begin + chunk)
        a, b = observations[first[part]], observations[second[part]]
        keep[part] = reached(a, b) & reached(b, a)
    keep &= first != second
    if across:
        # Where most states pass together (a test that ignores most of the state),
        # keep no more pairs across episodes than within them.
        within, rows = int(keep[:draws].sum()), np.flatnonzero(keep[draws:]) + draws
        if len(rows) > within:
            keep[rng.choice(rows, len(rows) - within, replace=False)] = False
    return observations[first[keep]], observations[second[keep]]


class PredictiveEncoder(nn.Module):
    """Trains an encoder by latent prediction and outcome supervision."""

    def __init__(self, encoder: nn.Module, feature_size: int, action_size: int, config):
        super().__init__()
        self.encoder, self.config = encoder, config
        self.target = deepcopy(encoder).requires_grad_(False)
        self.predictor = make_predictor(feature_size, action_size, config, head=True)
        self.budget = make_reach()

    @torch.no_grad()
    def update_target(self, tau: float = 0.005) -> None:
        for target, online in zip(
            self.target.parameters(), self.encoder.parameters(), strict=True
        ):
            target.lerp_(online, tau)

    def reach_logit(self, states: Tensor, goals: Tensor, budgets: Tensor) -> Tensor:
        """Logit of reaching the goal within the budget: a function of the budget
        minus the latent distance, so the geometry carries reachability."""
        encode, size = self.encoder, reach_size(self.config)
        delta = (encode(states) - encode(goals))[..., :size]
        distance = delta.square().sum(-1).add(1e-6).sqrt()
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
    """Latent prediction, variance-covariance and outcome terms, and with
    `invariance_weight` the invariance term. With a reach part, prediction and the
    variance-covariance term read the free dims only (the reach dims enter the
    predictor detached, never as its targets), and the outcome term's distance reads
    the reach dims (`PredictiveEncoder.reach_logit`); the invariance term reads all."""
    config = model.config
    split = reach_size(config) % config.latent_size
    pairs = ()
    if config.invariance_weight:
        *batch, first, second = batch
        pairs = (model.encoder(first) - model.encoder(second),)
    *context, targets, states, goals, budgets, reached = batch
    model.update_target()
    drop = config.transformer.token_mask if config.backbone == "transformer" else 0.0

    def encode(observations):
        # Masked latent prediction: the online encoder sees context observations
        # with tokens dropped; the EMA target encodes the full future observations.
        latent = (
            model.encoder(observations, drop=drop)
            if drop
            else model.encoder(observations)
        )
        if split:
            latent = torch.cat((latent[..., :split].detach(), latent[..., split:]), -1)
        return latent

    features = _features(encode, *context, config, horizon=config.encoder_horizon)
    with torch.no_grad():
        encoded = model.target(targets)[..., split:]
    rows = len(targets)
    online = model.encoder(targets.flatten(0, 1))[..., split:]
    regularizer = _variance_covariance(online)
    logits = model.reach_logit(states, goals, budgets)
    outcome = nn.functional.binary_cross_entropy_with_logits(
        logits, reached, reduction="none"
    )
    return (
        (model.predictor(features)[..., split:] - encoded, None),
        (_rows(config.variance_weight * regularizer, rows), None),
        ((config.outcome_weight * outcome).add(1e-8).sqrt(), None),
        *((gap * config.invariance_weight**0.5, None) for gap in pairs),
    )


@dataclass(frozen=True)
class PredictiveBatches:
    windows: tuple[Tensor, ...]
    outcomes: tuple[Tensor, ...]
    batch_size: int
    seed: tuple[int, ...]
    equivalents: tuple[Tensor, ...] = ()

    def __call__(self, step: int):
        rng = np.random.default_rng([*self.seed, step])
        rows = rng.integers(len(self.windows[0]), size=self.batch_size)
        pairs = rng.integers(len(self.outcomes[0]), size=self.batch_size)
        same = (
            rng.integers(len(self.equivalents[0]), size=self.batch_size)
            if self.equivalents
            else None
        )
        return (
            *(value[rows] for value in self.windows),
            *(value[pairs] for value in self.outcomes),
            *(value[same] for value in self.equivalents),
        )


def _fit_codec(training, outcomes, mean, scale, config, out, resume, equivalents):
    targets = tensor((training.targets - mean) / scale)
    observations = targets.flatten(0, 1)
    torch.manual_seed(stream_seed(config.seed, 601))
    codec = make_codec(config, observations.shape[-1])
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
        ), None
    if outcomes is None:
        raise ValueError("A predictive encoder needs outcomes labeled by success")
    if bool(config.invariance_weight) != (equivalents is not None):
        raise ValueError("The invariance term needs equivalent pairs, and only it")
    windows = (*_context_tensors(training.context, mean, scale), targets)
    feature_size = _features(
        codec.encode, *(value[:1] for value in windows[:-1]), config
    ).shape[-1]
    trained = train_stage(
        PredictiveEncoder(
            codec.encoder,
            feature_size,
            training.context.incoming_actions.shape[-1],
            config,
        ),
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
            ()
            if equivalents is None
            else tuple(tensor((value - mean) / scale) for value in equivalents),
        ),
        predictive_loss,
        steps=config.codec_updates,
        learning_rate=config.learning_rate,
        out=out / "encoder",
        resume=stage_resume(resume, "encoder"),
    )
    codec.encoder = trained.encoder.requires_grad_(False).eval()
    reach = trained.budget.requires_grad_(False).eval()
    encoded = _chunked(codec, codec.encode, (observations,), 2048)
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
    return codec.requires_grad_(False).eval(), reach


def fit(
    training: MaskedBatch,
    validation: MaskedBatch,
    mean: np.ndarray,
    scale: np.ndarray,
    config: CompletionConfig,
    out: Path,
    resume: Path | None = None,
    outcomes: Outcomes | None = None,
    *,
    equivalents: tuple[np.ndarray, np.ndarray] | None = None,
    codec: ObservationCodec | None = None,
    goal_codec: ObservationCodec | None = None,
    encoder_windows: MaskedBatch | None = None,
) -> LearnedCompletion:
    """Train the encoder, then the predictor and the flow on its frozen encodings.

    A predictive encoder needs `outcomes`, archive segments labeled with the task's
    success test (`label_outcomes`), and with `invariance_weight` the `equivalents`
    (`label_equivalents`). A given frozen `codec` is kept instead of training one. With
    a `goal_codec`, the predictor reads the goal through it: a path model. The encoder
    is trained on `encoder_windows` (sampled up to `encoder_horizon`) when given."""
    if bool(config.encoder_horizon) != (encoder_windows is not None) and codec is None:
        raise ValueError("Give encoder windows exactly when the encoder horizon is set")
    targets = tensor((training.targets - mean) / scale)
    reach = None
    if codec is None:
        codec, reach = _fit_codec(
            training if encoder_windows is None else encoder_windows,
            outcomes,
            mean,
            scale,
            config,
            out,
            resume,
            equivalents,
        )
    features = public_features(
        codec, training.context, mean, scale, config, goal_codec=goal_codec
    )
    validation_features = public_features(
        codec, validation.context, mean, scale, config, goal_codec=goal_codec
    )
    encoded_targets = _chunked(codec, codec.encode, (targets,), 256)
    validation_targets = _chunked(
        codec, codec.encode, (tensor((validation.targets - mean) / scale),), 256
    )
    torch.manual_seed(stream_seed(config.seed, 602))
    predictor = train_stage(
        make_predictor(
            features.shape[-1], training.context.incoming_actions.shape[-1], config
        ),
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
    forecast = _chunked(predictor, predictor, (features,), 512)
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
        make=lambda size, condition: make_flow(size, condition, config),
    )
    return LearnedCompletion(
        config, codec, predictor, generator, mean, scale, flow_scale, goal_codec, reach
    )
