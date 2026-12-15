"""Subgoals as key changes: the abstract completion trained to propose the next regions.

The abstract latent pulls states the success test cannot tell apart together, so a
trajectory sits in one region while nothing that decides success changes and leaves
it when something does. The outcome head decides: a state is in the region of an
anchor when the head gives it at least even odds of reaching the anchor within one
action, that is when its distance to the anchor is at most the head's one-action bias.
Walking a trajectory from a start, a key change is the first state outside the current
anchor's region, and it becomes the next anchor. No part of the success test enters.

`event_windows` draws masked windows as the time-grid completion does (history, a
hindsight endpoint at the window's end, its span as the budget), but the query
targets are the window's key changes in order, the endpoint standing for every query
after the last one. The query offsets the predictor reads stay the time grid of the
budget, which carries no information about where the changes fall. A duration model,
trained on the same windows, predicts the actions the demonstrator takes from one
anchor to the next, so the planner can give each hop its time.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from worth_reaching.data.trajectory_windows import (
    CompletionContext,
    ContinuousTrajectories,
    MaskedBatch,
    query_offsets,
)
from worth_reaching.models.codec import mlp


def region_radius(completion) -> float:
    """The latent distance within which the outcome head places a state in an
    anchor's region (probability at least 0.5 within one action)."""
    scale = completion.config.max_action_budget or completion.config.max_horizon
    with torch.no_grad():
        return float(completion.reach(torch.tensor([[1.0 / scale]]))[0, 0])


def key_changes(latents: np.ndarray, radius: float, start: int, end: int) -> list[int]:
    """Steps in (start, end] where the trajectory leaves the current anchor's region."""
    changes, anchor, t = [], latents[start], start
    while t < end:
        distance = np.linalg.norm(latents[t + 1 : end + 1] - anchor, axis=-1)
        outside = np.flatnonzero(distance > radius)
        if not len(outside):
            break
        t += int(outside[0]) + 1
        changes.append(t)
        anchor = latents[t]
    return changes


@dataclass(frozen=True, slots=True)
class EventWindows:
    batch: MaskedBatch
    origins: np.ndarray
    """Rows of the anchor each change was reached from (start or previous change)."""
    changes: np.ndarray
    """Rows of the key changes and, last in each window, of its endpoint."""
    steps: np.ndarray
    """Actions between each origin and change."""
    counts: np.ndarray
    """Key changes per window, before truncation to the query count."""


def event_windows(
    archive: ContinuousTrajectories,
    latents: np.ndarray,
    radius: float,
    rng: np.random.Generator,
    size: int,
    *,
    history: int,
    queries: int,
    max_horizon: int,
) -> EventWindows:
    """Masked windows whose query targets are key changes (see the module)."""
    lengths = archive.episode_lengths
    begins = archive.ends - lengths
    eligible = np.flatnonzero(lengths > queries)
    episodes = rng.choice(eligible, size=size)
    first, end = begins[episodes], archive.ends[episodes]
    start = rng.integers(first, end - queries)
    start = np.where(rng.random(size) < 0.25, first, start)
    available = np.minimum(end - start, max_horizon)
    spans = np.where(
        rng.random(size) < 0.25, available, rng.integers(queries + 1, available + 1)
    ).astype(np.int32)
    target_rows = np.empty((size, queries), dtype=np.int64)
    origins, changes, steps, counts = [], [], [], np.empty(size, dtype=np.int32)
    for i in range(size):
        s, endpoint = int(start[i]), int(start[i] + spans[i])
        found = key_changes(latents, radius, s, endpoint)
        counts[i] = len(found)
        kept = found[:queries]
        target_rows[i] = kept + [endpoint] * (queries - len(kept))
        path = [s, *kept] + ([endpoint] if len(found) <= queries else [])
        for a, b in zip(path, path[1:], strict=False):
            if b > a:
                origins.append(a)
                changes.append(b)
                steps.append(b - a)
    indexes = start[:, None] + np.arange(1 - history, 1)
    present = indexes >= first[:, None]
    history_rows = np.maximum(indexes, first[:, None])
    incoming = indexes > first[:, None]
    action_rows = np.where(incoming, indexes - 1, first[:, None])
    batch = MaskedBatch(
        CompletionContext(
            archive.observations[history_rows],
            np.where(incoming[..., None], archive.actions[action_rows], 0),
            present,
            archive.observations[start + spans],
            spans.copy(),
            query_offsets(spans, queries),
        ),
        archive.observations[target_rows],
    )
    return EventWindows(
        batch, np.array(origins), np.array(changes), np.array(steps), counts
    )


class Durations(nn.Module):
    """Log actions the demonstrator takes from one anchor to a key change."""

    def __init__(self, latent_size: int, width: int = 128):
        super().__init__()
        self.net = mlp(2 * latent_size, width, 1, layers=2)

    def forward(self, origins: Tensor, changes: Tensor) -> Tensor:
        return self.net(torch.cat((origins, changes), dim=-1))[..., 0]


def fit_durations(
    origins: np.ndarray,
    changes: np.ndarray,
    steps: np.ndarray,
    *,
    seed: int,
    updates: int = 4000,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
) -> Durations:
    """Least squares on log actions, so the prediction is a typical duration."""
    torch.manual_seed(seed)
    model = Durations(origins.shape[-1])
    a, b = torch.as_tensor(origins), torch.as_tensor(changes)
    y = torch.log(torch.as_tensor(steps, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    for _ in range(updates):
        rows = torch.as_tensor(rng.integers(len(y), size=batch_size))
        loss = torch.mean((model(a[rows], b[rows]) - y[rows]) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()
