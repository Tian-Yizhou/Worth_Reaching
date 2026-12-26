"""An executor that sees the chosen subgoal's whole route, in order, without times.

The planner's candidate is a point of a route the completion sampled in the abstract
latent. The route executor is conditioned on the current state and that route: up to
`POINTS` regions in order, the subgoal last, points already passed included. No time
enters; where on the route the state is, and the pace, are the network's to infer. It
generates the next `KEYS * 8` actions as `KEYS` keyframes in the real state space (a
flow); the tracker of the realizer moves toward the next keyframe.

Training, demonstrations only: a segment of 16 to `longest` actions, 1-`POINTS` points
evenly spaced on it, the last at its end (the completion's spacing); the current state
is uniform on the segment, so the points before it are the passed ones. With a
contribution (`models/contribution.py`), twice the batch is drawn and sorted by the
actions left to the segment's end, and of each two neighbours the one contributing more
is kept: the weight grows linearly with the rank among segments as far from their end.
Execution sees no score.

Hand-set: `POINTS` = 8 (the completion's queries), `KEYS` = 16 keyframes 8 actions
apart (128 actions), the minimum segment of 16 actions.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from worth_reaching.models.realization import RealizationConfig, _plain
from worth_reaching.models.training import (
    load_weights,
    regression,
    restore_weights,
    save_weights,
    tensor,
    train_stage,
    weights,
)
from worth_reaching.models.transformer import AdaBlock, sinusoid

POINTS = 8
KEYS = 16
STEPS = np.arange(1, KEYS + 1) * 8
SLOT = np.arange(1, POINTS + 1) / POINTS
"""A point's place in the order, not a time."""
MIN_SEGMENT = 16


class RouteVelocity(nn.Module):
    """Flow velocity of the keyframes' displacements given the state and the route:
    keyframe tokens and route-point tokens through AdaLN Transformer blocks."""

    def __init__(self, state_size: int, region_size: int, config: RealizationConfig):
        super().__init__()
        self.state_size, self.region_size = state_size, region_size
        self.keyframes = config.keyframes
        self.width = width = config.width
        self.token = nn.Linear(state_size + width, width)
        self.point = nn.Linear(region_size + width, width)
        self.absent = nn.Parameter(torch.zeros(width))
        self.kind = nn.Parameter(torch.randn(2, width) * 0.02)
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

    def forward(self, noisy, time, condition):
        state, steps, points, at = condition.split(
            (self.state_size, self.keyframes, POINTS * self.region_size, POINTS), -1
        )
        points = points.reshape(-1, POINTS, self.region_size)  # the subgoal is last
        keys = self.token(
            torch.cat(
                (
                    noisy.reshape(-1, self.keyframes, self.state_size),
                    sinusoid(steps, self.width),
                ),
                -1,
            )
        )
        route = self.point(
            torch.cat((points, sinusoid(at.clamp_min(0), self.width)), -1)
        )
        route = torch.where(at[..., None] < 0, self.absent, route)
        tokens = torch.cat((keys + self.kind[0], route + self.kind[1]), 1)
        context = self.time(sinusoid(time[:, 0], self.width)) + self.context(
            torch.cat((state, points[:, -1], sinusoid(at[:, -1], self.width)), -1)
        )
        for block in self.blocks:
            tokens = block(tokens, context)
        shift, scale = self.final_modulation(context)[:, None].chunk(2, -1)
        tokens = self.final_norm(tokens[:, : self.keyframes]) * (1 + scale) + shift
        return self.out(tokens).flatten(1)


def segments(archive, size: int, rng: np.random.Generator, longest: int):
    """(current rows, end rows, point rows [B, POINTS], present [B, POINTS])."""
    lengths = archive.episode_lengths
    begins = archive.ends - lengths
    episodes = rng.choice(np.flatnonzero(lengths >= MIN_SEGMENT), size=size)
    starts = rng.integers(begins[episodes], archive.ends[episodes] - MIN_SEGMENT + 1)
    spans = rng.integers(
        MIN_SEGMENT, np.minimum(archive.ends[episodes] - starts, longest) + 1
    )
    count = rng.integers(1, POINTS + 1, size=size)
    # 1..count in the last slots
    place = np.arange(POINTS)[None] - (POINTS - count[:, None]) + 1
    rows = starts[:, None] + np.rint(
        spans[:, None] * np.maximum(place, 0) / count[:, None]
    ).astype(np.int64)
    current = starts + np.floor(rng.random(size) * (spans + 1)).astype(np.int64)
    return current, starts + spans, rows, place >= 1


def chain_segments(archive, size: int, rng: np.random.Generator, next_change):
    """Segments whose points are the next 1-`POINTS` key changes after the current row
    (`next_change`: for every row, the first later row that begins a key change, or its
    episode's last row), the last at the segment's end."""
    lengths = archive.episode_lengths
    begins = archive.ends - lengths
    episodes = rng.choice(np.flatnonzero(lengths >= MIN_SEGMENT), size=size)
    current = rng.integers(begins[episodes], archive.ends[episodes])
    count = rng.integers(1, POINTS + 1, size=size)
    chain = np.empty((size, POINTS), np.int64)
    chain[:, 0] = next_change[current]
    for k in range(1, POINTS):
        chain[:, k] = next_change[chain[:, k - 1]]
    # Repeats at the episode's end are one point.
    distinct = np.concatenate(
        (np.ones((size, 1), bool), chain[:, 1:] != chain[:, :-1]), 1
    ).cumsum(1)
    count = np.minimum(count, distinct[:, -1])
    end = chain[np.arange(size), count - 1]
    place = np.arange(POINTS)[None] - (POINTS - count[:, None])
    rows = chain[np.arange(size)[:, None], np.maximum(place, 0)]
    return current, end, rows, place >= 0


def route_input(points: np.ndarray, present: np.ndarray):
    """Flattened route points (absent ones zero) and their places (absent: -1)."""
    flat = np.where(present[..., None], points, 0).reshape(len(points), -1)
    return flat, np.where(present, SLOT, -1)


@dataclass(frozen=True)
class RouteBatches:
    """Flow-matching batches of segments; `contribution` weights them when given."""

    archive: object
    regions: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    step_scale: np.ndarray
    size: int
    seed: int
    longest: int
    contribution: object = None
    chains: np.ndarray | None = None
    """`next_change` of every row: train on chains of key changes instead of evenly
    spaced points (`chain_segments`)."""

    def _draw(self, rng):
        if self.chains is not None:
            return chain_segments(self.archive, self.size, rng, self.chains)
        if self.contribution is None:
            return segments(self.archive, self.size, rng, self.longest)
        now, end, rows, present = segments(
            self.archive, 2 * self.size, rng, self.longest
        )
        pairs = np.argsort(end - now, kind="stable").reshape(-1, 2)
        better = self.contribution(now, end)[pairs].argmax(1)
        keep = pairs[np.arange(self.size), better]
        return now[keep], end[keep], rows[keep], present[keep]

    def __call__(self, step):
        rng, obs = (
            np.random.default_rng([self.seed, 3, step]),
            self.archive.observations,
        )
        now, end, rows, present = self._draw(rng)
        steps = np.broadcast_to(STEPS, (len(now), KEYS))
        keys = np.minimum(now[:, None] + STEPS, end[:, None])
        moved = (obs[keys] - obs[now][:, None]) / self.step_scale
        state = (obs[now] - self.mean) / self.scale
        target = tensor(moved.reshape(len(now), -1).astype(np.float32))
        points, slots = route_input(self.regions[rows], present)
        condition = tensor(
            np.concatenate((state, steps / self.longest, points, slots), 1).astype(
                np.float32
            )
        )
        noise = tensor(rng.standard_normal(target.shape, dtype=np.float32))
        time = tensor(rng.random((len(target), 1), dtype=np.float32))
        return noise + time * (target - noise), time, condition, target - noise


class RouteExecutor:
    def __init__(self, model: RouteVelocity, norms, longest: int):
        self.model, self.longest = model.eval(), longest
        self.mean, self.scale, self.step_scale = norms

    @property
    def region_size(self) -> int:
        return self.model.region_size

    def pack_routes(self, routes):
        """Pack ordered targets for either real or imagined tracking."""
        points = np.zeros((len(routes), POINTS, self.region_size), np.float32)
        present = np.zeros((len(routes), POINTS), bool)
        for i, route in enumerate(routes):
            route = route[-POINTS:]
            points[i, POINTS - len(route) :] = route
            present[i, POINTS - len(route) :] = True
        return route_input(points, present)

    def _inputs(self, state, routes):
        flat, slots = self.pack_routes(routes)
        state = np.repeat(((state - self.mean) / self.scale)[None], len(routes), 0)
        return state, flat, slots

    @torch.no_grad()
    def integrate(self, condition: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Transform supplied keyframe noise using the frozen controller flow."""
        for i in range(16):
            x = x + self.model(x, x.new_full((len(x), 1), i / 16), condition) / 16
        return x

    @torch.no_grad()
    def plans(self, state, route, seed: int, samples: int = 1):
        """Keyframes [samples, KEYS, D] and their offsets in actions [samples, KEYS]."""
        s, flat, slots = self._inputs(state, [route])
        condition = tensor(
            np.concatenate((s, STEPS[None] / self.longest, flat, slots), 1)
            .astype(np.float32)
            .repeat(samples, 0)
        )
        x = torch.randn(
            (samples, KEYS * len(state)),
            generator=torch.Generator().manual_seed(seed),
        )
        x = self.integrate(condition, x).numpy().reshape(samples, KEYS, -1)
        keys = state + x * self.step_scale
        return keys, np.broadcast_to(STEPS, (samples, KEYS))

    def save(self, path: Path, config: RealizationConfig, extra: dict) -> None:
        save_weights(
            path,
            {
                "model": weights(self.model),
                "mean": self.mean,
                "scale": self.scale,
                "step_scale": self.step_scale,
                "config": asdict(config),
                "region_size": self.region_size,
                "longest": self.longest,
                **extra,
            },
        )

    @classmethod
    def load(cls, path: Path) -> "RouteExecutor":
        """Weights saved by `save`, or by the script this was moved from (whose
        executors were trained with Scene's 750-action limit)."""
        v = load_weights(path)
        config = RealizationConfig(**_plain(v["config"]))
        model = RouteVelocity(len(v["mean"]), int(v["region_size"]), config)
        restore_weights(model, v["model"])
        longest = int(v["longest"]) if "longest" in v else 750
        return cls(model, (v["mean"], v["scale"], v["step_scale"]), longest)


def fit_route_executor(
    archive,
    regions: np.ndarray,
    norms,
    *,
    seed: int,
    longest: int,
    out: Path,
    config: RealizationConfig,
    contribution=None,
    chains: np.ndarray | None = None,
) -> RouteExecutor:
    """Train on the demonstrations `archive`, whose rows `regions` encodes in the
    abstract latent; `norms` (mean, scale, step scale) are the realizer's. With
    `chains` (every row's next key change), the points are key changes."""
    batches = RouteBatches(
        archive,
        regions,
        *norms,
        size=config.batch_size,
        seed=int(seed),
        longest=longest,
        contribution=contribution,
        chains=chains,
    )
    torch.manual_seed(int(seed))
    model = RouteVelocity(archive.observations.shape[-1], regions.shape[-1], config)
    model = train_stage(
        model,
        batches,
        regression,
        steps=config.updates,
        learning_rate=config.learning_rate,
        out=out,
    )
    return RouteExecutor(model.cpu(), norms, longest)
