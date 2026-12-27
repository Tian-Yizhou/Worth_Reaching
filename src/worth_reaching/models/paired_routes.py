"""Learn whole-instruction value differences from matched controller attempts."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from worth_reaching.data.play import SLOTS
from worth_reaching.models.training import stream_seed
from worth_reaching.models.trajectory_jepa import Context, Plan, TrajectoryJEPA
from worth_reaching.planning.route import Route


@dataclass(frozen=True)
class Intervention:
    routes: tuple[Route[np.ndarray], ...]
    gap: tuple[int, int]
    original: Plan

    @property
    def candidates(self) -> list[Route[np.ndarray]]:
        """Keep the original pool intact and add the two edits."""
        return [*self.original.routes, *self.routes[2:]]


def alternatives(
    model: TrajectoryJEPA, history, current, goal, remaining, *, seed: int
) -> Intervention:
    """Direct, full, omitted span and conditional replacement. Preserve a suffix."""
    args = history, current, goal, remaining
    rng = np.random.default_rng(stream_seed(seed, 0))
    size = int(rng.integers(2, SLOTS + 1))
    lo = int(rng.integers(size - 1))
    hi = int(rng.integers(lo + 1, size))
    proposal = model.plan(*args, seed=stream_seed(seed, 1), draws=1)
    full = proposal.routes[size]
    z = full.intermediates
    replacement = model.plan(
        *args, seed=stream_seed(seed, 2), draws=1, prefix=z[:lo], suffix=z[hi:]
    ).routes[hi - lo]
    return Intervention(
        (proposal.routes[0], full, full.without(lo, hi), replacement),
        (lo, hi),
        proposal,
    )


def outcome_loss(scores: Tensor, outcomes: Tensor, *, paired: bool) -> Tensor:
    """Average squared error on absolute outcomes and all unordered contrasts."""
    if scores.ndim != 2 or scores.shape != outcomes.shape or scores.size(1) < 2:
        raise ValueError("expected a matrix of matched outcomes")
    error = scores - outcomes
    absolute = error.square().mean()
    if not paired:
        return absolute
    # Mean squared pairwise difference is twice the unbiased sample variance.
    return (absolute + 2 * error.var(dim=1, correction=1).mean()) / 2


def fit_outcomes(
    model: TrajectoryJEPA, rows: list[dict], *, paired: bool, updates: int, seed: int
) -> None:
    """Update the existing critic only. Minibatch whole training contexts."""
    if not rows or updates < 1:
        raise ValueError("missing training contexts or updates")
    examples, hits = [], []
    for row in rows:
        if row["split"] != "train":
            raise ValueError("only training attempts may update the critic")
        routes = [np.asarray(r, np.float32) for r in row["targets"]]
        if (
            len(routes) != 4
            or len(routes[0]) != 1
            or any(not np.array_equal(r[-1], routes[0][0]) for r in routes)
        ):
            raise ValueError("inconsistent intervention targets")
        examples.append(
            model.route_inputs(
                row["history"],
                row["current"],
                routes[0][0],
                row["remaining"],
                [tuple(r[:-1]) for r in routes],
            )
        )
        hits.append(row["outcomes"])
    y = model.mean.new_tensor(hits)
    if y.shape != (len(rows), 4) or not ((y == 0) | (y == 1)).all():
        raise ValueError("expected binary terminal outcomes")
    contexts, points, masks = zip(*examples)
    data = [torch.cat(col) for col in zip(*contexts)]
    x, valid = torch.cat(points), torch.cat(masks)
    params = [*model.critic.parameters(), *model.value.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-4)
    rng = np.random.default_rng(seed)
    model.eval()
    for _ in range(updates):
        group = rng.choice(len(rows), size=min(32, len(rows)), replace=False)
        ix = (4 * group[:, None] + np.arange(4)).ravel()
        ctx = Context(*(v[ix] for v in data))
        score = model.logits(ctx, x[ix], valid[ix]).sigmoid().reshape(-1, 4)
        loss = outcome_loss(score, y[group], paired=paired)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
