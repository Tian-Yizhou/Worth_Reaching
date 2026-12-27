"""Train-time selection of ordered changes that predict a hidden endpoint."""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from worth_reaching.data.play import SLOTS
from worth_reaching.models.trajectory_jepa import (
    Examples,
    Table,
    TrajectoryJEPA,
    _pack,
)

# Bounded search, independent of episode length. Each permutation gives a
# uniform subset at every size. The transformer always sees chronological order.
DRAWS = 4


def predict_endpoint(model: TrajectoryJEPA, batch: Examples, keep: Tensor) -> Tensor:
    """Predict the endpoint from changes. Never pass the hindsight goal as input."""
    ctx, points, valid = batch[:3]
    # Difference BEFORE masking. Recomputing after removal would silently
    # fold the omitted changes into the next retained transition.
    delta = torch.diff(points, dim=1, prepend=ctx.current[:, None])
    visible, mask = _pack(delta, valid & keep)
    blind = ctx._replace(goal=torch.zeros_like(ctx.goal))
    h = model.predictor(
        blind, visible, mask, torch.zeros_like(mask), -3 * torch.ones_like(ctx.budget)
    )
    return ctx.current + model.latent(h[:, 0])


def _ranks(valid, draws, generator):
    shape = (len(valid), draws, SLOTS)
    key = torch.rand(shape, device=valid.device, generator=generator)
    return key.masked_fill(~valid[:, None], 2).argsort(2).argsort(2)


def _masks(valid, generator):
    ranks = _ranks(valid, DRAWS, generator)
    lengths = torch.arange(1, SLOTS, device=valid.device)
    subsets = (ranks[:, :, None] < lengths[:, None]).flatten(1, 2)
    # Explicit endpoints make the full sequence a guaranteed feasible fallback.
    return torch.cat(
        (torch.zeros_like(valid[:, None]), subsets & valid[:, None], valid[:, None]),
        dim=1,
    )


@torch.no_grad()
def select_changes(
    model: TrajectoryJEPA, batch: Examples, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """Find the shortest sampled subset matching full-input prediction error."""
    masks = _masks(batch.valid, generator)
    n, count = masks.shape[:2]
    repeated = Examples(
        batch.context.repeat(count),
        *(x.repeat_interleave(count, dim=0) for x in batch[1:]),
    )
    pred = predict_endpoint(model, repeated, masks.flatten(0, 1))
    errors = (pred - repeated.context.goal).square().mean(-1).view(n, count)
    if not torch.isfinite(errors).all():
        raise ValueError("non-finite endpoint error")
    sizes = masks.sum(2)
    feasible = errors <= errors[:, -1:]
    minimum = sizes.masked_fill(~feasible, SLOTS + 1).amin(1, keepdim=True)
    best = errors.masked_fill(sizes != minimum, torch.inf).argmin(1)
    rows = torch.arange(n, device=errors.device)
    selected = masks[rows, best]
    random = _ranks(batch.valid, 1, generator)[:, 0] < minimum
    return selected, random


def prepare_targets(
    model: TrajectoryJEPA,
    train: Table,
    val: Table,
    *,
    mode: str,
    updates: int,
    batch_size: int,
    seed: int,
    out: Path,
) -> dict:
    """Same pretraining for all arms. Filter only the generator's training rows."""
    if mode not in ("predictive", "random", "full"):
        raise ValueError("unknown change targets")
    device = model.mean.device
    generator = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    for _ in range(updates):
        idx = torch.randint(
            len(train.positive), (batch_size,), device=device, generator=generator
        )
        b = train.get(train.positive[idx], completion=True)
        fraction = torch.rand((batch_size, 1), device=device, generator=generator)
        keep = torch.rand(b.valid.shape, device=device, generator=generator) < fraction
        loss = (predict_endpoint(model, b, keep) - b.context.goal).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    model.eval()
    model.save(out / "selector.pt")
    report = {}
    for name, table in (("train", train), ("val", val)):
        with torch.no_grad():
            idx = table.positive
            full = table.get(idx, completion=True)
            chunks = [
                select_changes(model, table.get(i, completion=True), generator)
                for i in idx.split(64)
            ]
            kept, random = (torch.cat(group) for group in zip(*chunks))
            masks = dict(full=full.valid, predictive=kept, random=random)
            records = {
                k: table.rows[k][idx].cpu().numpy()
                for k in ("now", "first", "goal", "middle")
            }
            np.savez_compressed(
                out / f"{name}-changes.npz",
                **records,
                **{k: v.cpu().numpy() for k, v in masks.items()},
            )
            errors = {}
            for key, mask in dict(empty=torch.zeros_like(kept), **masks).items():
                # Post-selection errors use the same endpoint as the search.
                # Only empty and full are unselected prediction checks.
                residuals = []
                for i, keep in zip(idx.split(512), mask.split(512), strict=True):
                    b = table.get(i, completion=True)
                    pred = predict_endpoint(model, b, keep)
                    residuals.append((pred - b.context.goal).square().mean(-1))
                errors[key] = float(torch.cat(residuals).mean())
            report[name] = dict(
                windows=len(idx),
                available=int(full.valid.sum()),
                retained=int(kept.sum()),
                endpoint_mse=errors,
            )
            if name == "train":
                table.completion_keep = torch.zeros_like(
                    table.rows["middle"], dtype=torch.bool
                )
                table.completion_keep[idx] = masks[mode]
    return report
