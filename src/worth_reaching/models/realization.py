"""Realize an abstract subgoal region as a trajectory in the real state space.

A point of the abstract latent stands for every state the task's success test cannot
tell apart from it, a region that can be achieved in many ways. The realization model
generates one of them: from the current state, a trajectory of `keyframes` states at
the offsets `round(i·k / keyframes)`, `i = 1 … keyframes`, whose last state lies in the
region. It is a conditional flow over the keyframes' displacements from the current
state, a DiT with one token per keyframe, conditioned on the current state, the region
and the span `k`. Every archive segment from `s_t` to `s_{t+k}` is a training example,
with the abstract encoding of `s_{t+k}` as its region, so no labels are needed and the
trajectories follow what the agent can physically do.

The tracker is the executor in the state space: a policy `π(a | s, s', j)` trained by
regression on archive actions to move from `s` toward the state `s'` recorded `j ≤ reach`
steps later. It follows the keyframes one after another.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from worth_reaching.data.trajectory_windows import ContinuousTrajectories
from worth_reaching.models.codec import mlp
from worth_reaching.models.training import (
    regression,
    restore_weights,
    tensor,
    train_stage,
    weights,
)
from worth_reaching.models.transformer import AdaBlock, sinusoid


@dataclass(frozen=True, slots=True)
class RealizationConfig:
    keyframes: int = 16
    """States generated per trajectory, evenly spaced over the span."""
    min_span: int = 16
    max_span: int = 256
    width: int = 256
    depth: int = 4
    heads: int = 4
    updates: int = 100_000
    batch_size: int = 256
    learning_rate: float = 3e-4
    flow_steps: int = 16

    def __post_init__(self) -> None:
        if not 1 <= self.keyframes <= self.min_span <= self.max_span:
            raise ValueError("Use 1 <= keyframes <= min_span <= max_span")
        if min(self.width, self.depth, self.heads, self.updates, self.batch_size) < 1:
            raise ValueError("Sizes and updates must be positive")
        if self.flow_steps < 1 or self.learning_rate <= 0:
            raise ValueError("Use positive flow steps and learning rate")


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    reach: int = 16
    """The largest step gap the tracker is trained to close."""
    width: int = 512
    layers: int = 3
    updates: int = 100_000
    batch_size: int = 1024
    learning_rate: float = 3e-4

    def __post_init__(self) -> None:
        if min(self.reach, self.width, self.layers, self.updates, self.batch_size) < 1:
            raise ValueError("Sizes and updates must be positive")
        if self.learning_rate <= 0:
            raise ValueError("Use a positive learning rate")


def _plain(settings: dict) -> dict:
    """Settings as Python numbers: `save_weights` stores them as arrays."""
    return {
        name: value.item() if isinstance(value, np.ndarray) else value
        for name, value in settings.items()
    }


def offsets(spans: np.ndarray, keyframes: int) -> np.ndarray:
    """Keyframe offsets `[B, keyframes]`, increasing, the last equal to the span."""
    spans = np.asarray(spans, dtype=np.float64)[:, None]
    steps = np.arange(1, keyframes + 1) / keyframes
    return np.maximum(np.rint(spans * steps), 1).astype(np.int64)


class KeyframeVelocity(nn.Module):
    """Velocity of the normalized keyframe displacements `[B, K·D]` at flow time `[B, 1]`
    given the condition `[current state D, region L, span 1, offsets K]`."""

    def __init__(self, state_size: int, region_size: int, config: RealizationConfig):
        super().__init__()
        self.state_size, self.region_size = state_size, region_size
        self.keyframes, width = config.keyframes, config.width
        self.width = width
        self.token = nn.Linear(state_size + width, width)
        self.position = nn.Parameter(torch.zeros(config.keyframes, width))
        nn.init.normal_(self.position, std=0.02)
        self.time = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.context = nn.Sequential(
            nn.Linear(state_size + region_size + width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(
            AdaBlock(width, config.heads) for _ in range(config.depth)
        )
        self.final_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, state_size)
        for layer in (self.final_modulation[-1], self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, noisy: Tensor, time: Tensor, condition: Tensor) -> Tensor:
        state, region, span, steps = condition.split(
            (self.state_size, self.region_size, 1, self.keyframes), -1
        )
        tokens = self.token(
            torch.cat(
                (
                    noisy.reshape(-1, self.keyframes, self.state_size),
                    sinusoid(steps, self.width),
                ),
                -1,
            )
        )
        tokens = tokens + self.position
        context = self.time(sinusoid(time[:, 0], self.width)) + self.context(
            torch.cat((state, region, sinusoid(span[:, 0], self.width)), -1)
        )
        for block in self.blocks:
            tokens = block(tokens, context)
        shift, scale = self.final_modulation(context)[:, None].chunk(2, -1)
        tokens = self.final_norm(tokens) * (1 + scale) + shift
        return self.out(tokens).flatten(1)


@dataclass(frozen=True)
class SegmentBatches:
    """Archive segments: the start state, the keyframes after it and the region of its
    end, with the flow path toward the normalized displacements."""

    archive: ContinuousTrajectories
    regions: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    step_scale: np.ndarray
    config: RealizationConfig
    seed: int

    def __call__(self, step: int):
        rng = np.random.default_rng([self.seed, 3, step])
        starts, spans = segment_starts(self.archive, self.config, rng)
        return realization_example(self, starts, spans, rng)


def segment_starts(archive, config: RealizationConfig, rng: np.random.Generator):
    """Start rows with at least `min_span` steps left in their episode, and spans."""
    lengths = archive.episode_lengths
    begins = archive.ends - lengths
    eligible = np.flatnonzero(lengths >= config.min_span)
    if not len(eligible):
        raise ValueError("No episode is as long as the shortest span")
    episodes = rng.choice(eligible, size=config.batch_size)
    starts = rng.integers(
        begins[episodes], archive.ends[episodes] - config.min_span + 1
    )
    longest = np.minimum(archive.ends[episodes] - starts, config.max_span)
    spans = rng.integers(config.min_span, longest + 1)
    return starts, spans


def realization_example(batches: SegmentBatches, starts, spans, rng):
    config, archive = batches.config, batches.archive
    steps = offsets(spans, config.keyframes)
    current = archive.observations[starts]
    keyframes = archive.observations[starts[:, None] + steps]
    displacement = (keyframes - current[:, None]) / batches.step_scale
    target = tensor(displacement.reshape(len(starts), -1))
    condition = tensor(
        np.concatenate(
            (
                (current - batches.mean) / batches.scale,
                batches.regions[starts + spans],
                spans[:, None] / config.max_span,
                steps / config.max_span,
            ),
            axis=1,
        )
    )
    noise = tensor(rng.standard_normal(target.shape, dtype=np.float32))
    time = tensor(rng.random((len(target), 1), dtype=np.float32))
    return noise + time * (target - noise), time, condition, target - noise


class Realization:
    """The trained realization model with its normalization."""

    def __init__(self, model: KeyframeVelocity, config: RealizationConfig, norms):
        self.model, self.config = model.eval(), config
        self.mean, self.scale, self.step_scale = norms

    @torch.no_grad()
    def sample(
        self,
        state: np.ndarray,
        region: np.ndarray,
        span: int,
        seed: int,
        samples: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """`samples` trajectories `[samples, keyframes, D]` from one state into the
        region within `span` steps, and their offsets."""
        config = self.config
        span = int(np.clip(span, config.keyframes, config.max_span))
        steps = offsets(np.array([span]), config.keyframes)
        condition = tensor(
            np.concatenate(
                (
                    (state - self.mean) / self.scale,
                    region,
                    [span / config.max_span],
                    steps[0] / config.max_span,
                )
            )[None].repeat(samples, 0)
        )
        current = torch.randn(
            (samples, config.keyframes * len(state)),
            generator=torch.Generator().manual_seed(seed),
        )
        for index in range(config.flow_steps):
            time = current.new_full((samples, 1), index / config.flow_steps)
            current = current + self.model(current, time, condition) / config.flow_steps
        displacement = current.numpy().reshape(samples, config.keyframes, len(state))
        return state + displacement * self.step_scale, steps[0]

    @property
    def weights(self) -> dict:
        return {
            "model": weights(self.model),
            "mean": self.mean,
            "scale": self.scale,
            "step_scale": self.step_scale,
            "config": asdict(self.config),
            "region_size": self.model.region_size,
        }

    @classmethod
    def from_weights(cls, values: dict) -> "Realization":
        config = RealizationConfig(**_plain(values["config"]))
        model = KeyframeVelocity(
            len(values["mean"]), int(values["region_size"]), config
        )
        restore_weights(model, values["model"])
        return cls(
            model, config, (values["mean"], values["scale"], values["step_scale"])
        )


def fit_realization(
    archive: ContinuousTrajectories,
    regions: np.ndarray,
    config: RealizationConfig,
    *,
    seed: int,
    out: Path,
) -> Realization:
    """Fit the realization model; `regions` are the abstract encodings of every archive
    observation."""
    if len(regions) != len(archive.observations):
        raise ValueError("Give one region encoding per archive observation")
    observations = archive.observations
    mean = observations.mean(0)
    scale = np.maximum(observations.std(0), 1e-3).astype(np.float32)
    rng = np.random.default_rng([seed, 4])
    starts, spans = segment_starts(
        archive, RealizationConfig(**{**asdict(config), "batch_size": 65536}), rng
    )
    steps = offsets(spans, config.keyframes)
    moved = observations[starts[:, None] + steps] - observations[starts][:, None]
    step_scale = np.maximum(moved.reshape(-1, moved.shape[-1]).std(0), 1e-3)
    norms = (mean.astype(np.float32), scale, step_scale.astype(np.float32))
    torch.manual_seed(seed)
    model = KeyframeVelocity(observations.shape[-1], regions.shape[-1], config)
    batches = SegmentBatches(
        archive, regions.astype(np.float32), *norms, config=config, seed=seed
    )
    model = train_stage(
        model,
        batches,
        regression,
        steps=config.updates,
        learning_rate=config.learning_rate,
        out=out,
    )
    return Realization(model, config, norms)


class Tracker(nn.Module):
    """`π(a | s, s', j)`: the action that moves `s` toward `s'`, `j` steps away."""

    def __init__(self, state_size: int, action_size: int, config: TrackerConfig):
        super().__init__()
        self.config = config
        self.net = mlp(
            2 * state_size + 1, config.width, action_size, layers=config.layers
        )
        self.register_buffer("mean", torch.zeros(state_size))
        self.register_buffer("scale", torch.ones(state_size))

    def forward(self, state: Tensor, target: Tensor, gap: Tensor) -> Tensor:
        state = (state - self.mean) / self.scale
        target = (target - self.mean) / self.scale
        return self.net(torch.cat((state, target - state, gap / self.config.reach), -1))

    @torch.no_grad()
    def act(self, state: np.ndarray, target: np.ndarray, gap: int) -> np.ndarray:
        gap = float(np.clip(gap, 1, self.config.reach))
        action = self(tensor(state[None]), tensor(target[None]), tensor([[gap]]))
        return action[0].clamp(-1, 1).numpy()


@dataclass(frozen=True)
class TrackerBatches:
    archive: ContinuousTrajectories
    config: TrackerConfig
    seed: int

    def __call__(self, step: int):
        rng = np.random.default_rng([self.seed, 5, step])
        archive, config = self.archive, self.config
        lengths = archive.episode_lengths
        begins = archive.ends - lengths
        eligible = np.flatnonzero(lengths >= 1)
        episodes = rng.choice(eligible, size=config.batch_size)
        rows = rng.integers(begins[episodes], archive.ends[episodes])
        gaps = rng.integers(1, config.reach + 1, size=len(rows))
        gaps = np.minimum(gaps, archive.ends[episodes] - rows)
        return (
            tensor(archive.observations[rows]),
            tensor(archive.observations[rows + gaps]),
            tensor(gaps[:, None].astype(np.float32)),
            tensor(archive.actions[rows]),
        )


def fit_tracker(
    archive: ContinuousTrajectories, config: TrackerConfig, *, seed: int, out: Path
) -> Tracker:
    """Regress archive actions on the state, a state up to `reach` steps later and the
    gap."""
    observations = archive.observations
    torch.manual_seed(seed)
    model = Tracker(observations.shape[-1], archive.actions.shape[-1], config)
    model.mean.copy_(tensor(observations.mean(0)))
    model.scale.copy_(tensor(np.maximum(observations.std(0), 1e-3)))
    model = train_stage(
        model,
        TrackerBatches(archive, config, seed),
        regression,
        steps=config.updates,
        learning_rate=config.learning_rate,
        out=out,
    )
    return model.eval()


def tracker_weights(model: Tracker) -> dict:
    return {
        "model": weights(model),
        "config": asdict(model.config),
        "sizes": [model.mean.shape[0], model.net[-1].out_features],
    }


def tracker_from_weights(values: dict) -> Tracker:
    state_size, action_size = (int(v) for v in values["sizes"])
    model = Tracker(state_size, action_size, TrackerConfig(**_plain(values["config"])))
    restore_weights(model, values["model"])
    return model.eval()
