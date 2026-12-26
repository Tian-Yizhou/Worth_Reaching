"""One bidirectional predictor for latent infilling and action-conditioned dynamics."""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from worth_reaching.data.play import PAST, SLOTS, Play, history_rows
from worth_reaching.models.training import (
    load_weights,
    restore_weights,
    save_weights,
    weights,
)
from worth_reaching.models.trajectory_jepa import Context, RouteTransformer, Table
from worth_reaching.planning.route import Route

UNROLL = 4


def _starts(play: Play, horizon: int) -> np.ndarray:
    """All starts with a full action sequence and an observed endpoint."""
    rows = np.arange(len(play.z))
    return rows[rows + horizon <= play.ends[np.searchsorted(play.ends, rows)]]


class UnifiedJEPA(nn.Module):
    def __init__(
        self, mean, scale, step_scale, actions: int, width: int = 128, depth: int = 3
    ):
        super().__init__()
        self.actions, self.width, self.depth = actions, width, depth
        for name, x in (("mean", mean), ("scale", scale), ("step_scale", step_scale)):
            self.register_buffer(name, torch.as_tensor(x, dtype=torch.float32))
        d = len(self.mean)
        obs = len(self.step_scale) - d
        self.core = RouteTransformer(d, actions, width, depth)
        self.read = nn.Linear(width, d)
        # Public observations are needed to close the loop with the frozen tracker.
        self.sense = nn.Linear(obs, width)
        self.decode = nn.Linear(width, obs)

    def normalize(self, z):
        return (z - self.mean) / self.scale

    def complete(
        self, ctx: Context, points: Tensor, valid: Tensor, hidden: Tensor
    ) -> Tensor:
        visible = points.masked_fill((hidden | ~valid)[..., None], 0)
        tokens = self.core(ctx, visible, valid, hidden, -torch.ones_like(ctx.budget))
        return self.read(tokens[:, -SLOTS:])

    def advance(self, state: Tensor, action: Tensor) -> Tensor:
        """Normalized [z, observation] at t+1. No goal, route or future state input."""
        z, obs = state.split((len(self.mean), self.decode.out_features), -1)
        tokens = torch.stack(
            (
                self.core.history(torch.cat((z, action), -1)),
                self.sense(obs),
                self.core.missing.expand(len(z), -1),
            ),
            1,
        )
        query = self.core.body(tokens + self.core.pos[:3])[:, -1]
        delta = torch.cat((self.read(query), self.decode(query)), -1)
        return state + delta * self.step_scale

    @torch.no_grad()
    def propose(
        self, history, current, goal, remaining: float, *, prefix=(), suffix=()
    ) -> list[Route]:
        """One conditional mean per feasible gap length, including zero."""
        room = SLOTS - len(prefix) - len(suffix)
        if room < 0 or not 0 < remaining <= 1:
            raise ValueError("invalid anchors or remaining budget")
        h = self.mean.new_zeros(1, PAST, len(self.mean) + self.actions)
        rows = history_rows(np.array([0]), np.array([len(history)]))[0]
        for j, i in enumerate(rows):
            if i >= 0:
                z, a = history[i]
                h[0, j] = torch.cat(
                    (self.normalize(self.mean.new_tensor(z)), self.mean.new_tensor(a))
                )
        ctx = Context(
            h,
            torch.as_tensor(rows >= 0, device=h.device)[None],
            self.normalize(self.mean.new_tensor(current))[None],
            self.normalize(self.mean.new_tensor(goal))[None],
            self.mean.new_tensor([remaining]),
        ).repeat(room + 1)
        points = h.new_zeros(room + 1, SLOTS, len(self.mean))
        valid = torch.zeros((room + 1, SLOTS), device=h.device, dtype=torch.bool)
        hidden = torch.zeros_like(valid)
        for k in range(room + 1):
            for j, z in enumerate((*prefix, *([None] * k), *suffix)):
                valid[k, j] = True
                if z is None:
                    hidden[k, j] = True
                else:
                    points[k, j] = self.normalize(self.mean.new_tensor(z))
        fills = (
            (self.complete(ctx, points, valid, hidden) * self.scale + self.mean)
            .cpu()
            .numpy()
        )
        return [
            Route(goal, (*prefix, *row[len(prefix) : len(prefix) + k], *suffix))
            for k, row in enumerate(fills)
        ]

    def save(self, path: Path) -> None:
        save_weights(
            path,
            dict(
                net=weights(self),
                actions=self.actions,
                width=self.width,
                depth=self.depth,
            ),
        )

    @classmethod
    def load(cls, path: Path) -> "UnifiedJEPA":
        data = load_weights(path)
        net = data["net"]
        model = cls(
            net["mean"],
            net["scale"],
            net["step_scale"],
            int(data["actions"]),
            int(data["width"]),
            int(data["depth"]),
        )
        return restore_weights(model, net)


def initialize(play: Play, obs_scale: np.ndarray) -> UnifiedJEPA:
    scale = play.z.std(0).clip(1e-5)
    rows = _starts(play, 1)
    state = np.concatenate((play.z / scale, play.observations / obs_scale), -1)
    step = (state[rows + 1] - state[rows]).std(0).clip(1e-5)
    return UnifiedJEPA(play.z.mean(0), scale, step, play.actions.shape[1])


class WorldTable(Table):
    def __init__(self, play, indices, model, encoder):
        super().__init__(play, indices, model)
        obs = (play.observations - encoder.mean) / encoder.scale
        self.state = torch.cat((self.z, self.z.new_tensor(obs)), dim=1)
        self.starts = torch.as_tensor(_starts(play, UNROLL), device=self.z.device)
        self.play = play
        b = self.get(self.positive, completion=True)
        self.gaps = self.positive[b.valid.any(1)]
        if not len(self.gaps):
            raise ValueError("no nonempty successful gaps")

    def segment(self, starts, horizon):
        ix = starts[:, None] + torch.arange(horizon + 1, device=starts.device)
        return self.state[ix], self.actions[ix[:, :-1]]


def _gap(model, batch, rng):
    n = batch.valid.sum(1)
    u = torch.rand((3, len(n)), generator=rng, device=n.device)
    left = (u[0] * n).long()
    right = left + 1 + (u[1] * (n - left)).long()
    pos = torch.arange(SLOTS, device=n.device)
    hidden = batch.valid & (
        (u[2] < 0.5)[:, None] | ((pos >= left[:, None]) & (pos < right[:, None]))
    )
    prediction = model.complete(batch.context, batch.points, batch.valid, hidden)
    error = (prediction - batch.points).square().mean(-1)
    return (error * hidden).sum() / hidden.sum()


@torch.no_grad()
def diagnostics(model, table, seed):
    model.eval()
    device = model.mean.device
    rng = torch.Generator(device=device).manual_seed(seed)
    b = table.get(table.gaps[:512], completion=True)
    metrics = {"gap_mse": float(_gap(model, b, rng))}
    # Same starts for every horizon, including the persistence and shuffle controls.
    horizons = [k for k in (1, 16, 128, 500, 750) if len(_starts(table.play, k))]
    starts = np.random.default_rng(seed).choice(_starts(table.play, max(horizons)), 256)
    state, actions = table.segment(
        torch.as_tensor(starts, device=device), max(horizons)
    )
    current = state[:, 0].repeat(2, 1)
    actions = torch.cat((actions, actions.roll(1, 0)))
    d = len(model.mean)
    for i in range(max(horizons)):
        current = model.advance(current, actions[:, i])
        if i + 1 in horizons:
            y = state[:, i + 1]
            forecast, shuffled = current.chunk(2)

            def error(x):
                return float((y[:, :d] - x[:, :d]).square().mean())

            metrics[str(i + 1)] = dict(
                latent_mse=error(forecast),
                shuffled=error(shuffled),
                persistence=error(state[:, 0]),
                obs_mse=float((y[:, d:] - forecast[:, d:]).square().mean()),
            )
    return metrics


def fit(
    model: UnifiedJEPA,
    train: WorldTable,
    val: WorldTable,
    *,
    updates: int,
    batch_size: int,
    seed: int,
) -> dict:
    """Equal weight to gap prediction, latent dynamics and controller observations."""
    model.train()
    device = model.mean.device
    rng = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    def draw(pool):
        return pool[
            torch.randint(len(pool), (batch_size,), generator=rng, device=device)
        ]

    for _ in range(updates):
        gap = _gap(model, train.get(draw(train.gaps), completion=True), rng)
        states, actions = train.segment(draw(train.starts), UNROLL)
        x = states[:, 0]
        dynamics = 0
        for k in range(UNROLL):
            x = model.advance(x, actions[:, k])
            err = ((x - states[:, k + 1]) / model.step_scale).square() / (k + 1)
            d = len(model.mean)
            dynamics = dynamics + err[:, :d].mean() + err[:, d:].mean()
        loss = gap + dynamics / UNROLL
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return diagnostics(model, val, seed)
