"""Masked latent infilling and whole-route evaluation from unsegmented play.

The JEPA targets are frozen embeddings. The critic sees complete instructions
and observed budgeted outcomes. Its estimates are observational, not causal.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from worth_reaching.data.play import PAST, SLOTS, Play, history_rows
from worth_reaching.models.training import (
    load_weights,
    restore_weights,
    save_weights,
    weights,
)
from worth_reaching.planning.route import Route


class Context(NamedTuple):
    history: Tensor
    present: Tensor
    current: Tensor
    goal: Tensor
    budget: Tensor

    def repeat(self, n: int) -> "Context":
        return Context(*(x.repeat_interleave(n, dim=0) for x in self))


class Examples(NamedTuple):
    context: Context
    points: Tensor
    valid: Tensor
    hit: Tensor
    hindsight: Tensor


class Table:
    """Index the fixed encoder targets without putting future actions in context."""

    def __init__(self, play: Play, indices: dict, model: "TrajectoryJEPA"):
        device = model.mean.device
        self.z = model.normalize(
            torch.as_tensor(play.z, device=device, dtype=torch.float32)
        )
        self.actions = torch.as_tensor(play.actions, device=device, dtype=torch.float32)
        self.rows = {k: torch.as_tensor(v, device=device) for k, v in indices.items()}
        self.positive = torch.where(self.rows["hindsight"] & self.rows["hit"])[0]
        self.completion_keep: Tensor | None = None
        if not len(self.positive):
            raise ValueError("no successful hindsight windows")

    def get(self, idx: Tensor, *, completion: bool = False) -> Examples:
        r = {k: v[idx] for k, v in self.rows.items()}
        past = r["past"]
        history = torch.cat(
            (self.z[past.clamp_min(0)], self.actions[past.clamp_min(0)]), -1
        )
        ctx = Context(
            history.masked_fill((past < 0)[..., None], 0),
            past >= 0,
            self.z[r["now"]],
            self.z[r["goal"]],
            r["budget"].float(),
        )
        valid = r["middle"] >= 0
        if completion:
            # Only the generator sees first-hit truncation. Giving the critic
            # outcome-dependent padding would leak its binary target.
            valid = valid & (r["middle"] < r["first"][:, None])
        points = self.z[r["middle"].clamp_min(0)].masked_fill(~valid[..., None], 0)
        if completion and self.completion_keep is not None:
            points, valid = _pack(points, valid & self.completion_keep[idx])
        return Examples(ctx, points, valid, r["hit"], r["hindsight"])


class RouteTransformer(nn.Module):
    """Joint bidirectional attention over past, state, budget, goal and future."""

    def __init__(self, d: int, actions: int, width: int, depth: int):
        super().__init__()
        self.history = nn.Linear(d + actions, width)
        self.state = nn.Linear(d, width)
        self.query = nn.Linear(2, width)
        self.pos = nn.Parameter(0.02 * torch.randn(3 + PAST + SLOTS, width))
        self.missing = nn.Parameter(0.02 * torch.randn(width))
        layer = nn.TransformerEncoderLayer(
            width, 4, 4 * width, dropout=0.0, batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(
            layer, depth, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )

    def forward(self, ctx, points, valid, hidden, time):
        query = self.query(torch.stack((ctx.budget, time), 1))[:, None]
        tokens = torch.cat(
            (
                query,
                self.history(ctx.history),
                self.state(ctx.current)[:, None],
                self.state(ctx.goal)[:, None],
                self.state(points) + hidden[..., None] * self.missing,
            ),
            1,
        )
        pad = F.pad(~ctx.present, (1, 2), value=False)
        return self.body(
            tokens + self.pos, src_key_padding_mask=torch.cat((pad, ~valid), 1)
        )


def _pack(points, keep):
    """Left-align in original order, preserving repeated occurrences."""
    order = (~keep).long().argsort(dim=1, stable=True)
    valid = keep.gather(1, order)
    packed = points.gather(1, order[..., None].expand_as(points))
    return packed.masked_fill(~valid[..., None], 0), valid


@dataclass(frozen=True)
class Plan:
    routes: list[Route[np.ndarray]]
    scores: np.ndarray

    @property
    def best(self) -> Route[np.ndarray]:
        return self.routes[int(self.scores.argmax())]


class TrajectoryJEPA(nn.Module):
    def __init__(
        self,
        mean: np.ndarray,
        scale: np.ndarray,
        actions: int,
        width: int = 128,
        depth: int = 3,
    ):
        super().__init__()
        d = len(mean)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer(
            "scale", torch.as_tensor(scale, dtype=torch.float32).clamp_min(1e-5)
        )
        self.actions, self.width, self.depth = actions, width, depth
        self.predictor = RouteTransformer(d, actions, width, depth)
        self.latent = nn.Linear(width, d)
        self.velocity = nn.Linear(width, d)
        self.length = nn.Linear(width, SLOTS + 1)
        self.critic = RouteTransformer(d, actions, width, depth)
        self.value = nn.Linear(width, 1)

    def normalize(self, x):
        return (x - self.mean) / self.scale

    def logits(self, ctx: Context, points: Tensor, valid: Tensor) -> Tensor:
        features = self.critic(
            ctx, points, valid, torch.zeros_like(valid), torch.zeros_like(ctx.budget)
        )
        return self.value(features[:, 0]).squeeze(-1)

    def predict(
        self, ctx: Context, points: Tensor, valid: Tensor, hidden: Tensor
    ) -> Tensor:
        # The actual masked targets cannot enter this path, including at validation.
        visible = points.masked_fill(hidden[..., None], 0)
        h = self.predictor(ctx, visible, valid, hidden, -torch.ones_like(ctx.budget))
        return self.latent(h[:, -SLOTS:])

    def flow(self, ctx, x, valid, hidden, t):
        return self.velocity(self.predictor(ctx, x, valid, hidden, t)[:, -SLOTS:])

    @torch.no_grad()
    def improve(self, ctx, points, valid, hidden, generator):
        """Distill the best of the observed fill, the empty gap and two subsequences.
        Compare joint values. Outside the gap all instructions stay in order.
        """
        random = torch.rand(
            (len(points), 2, SLOTS), device=points.device, generator=generator
        )
        subsets = torch.cat(
            (
                hidden[:, None],
                torch.zeros_like(hidden[:, None]),
                hidden[:, None] & (random < 0.5),
            ),
            1,
        )
        keep = (valid & ~hidden)[:, None] | subsets
        repeated = points.repeat_interleave(4, 0)
        packed, mask = _pack(repeated, keep.flatten(0, 1))
        scores = self.logits(ctx.repeat(4), packed, mask).view(-1, 4)
        ix = torch.arange(len(points), device=points.device)
        # Keep imitation in half the rows, even when the critic prefers skipping.
        use = torch.rand(len(points), device=points.device, generator=generator) < 0.5
        chosen = keep[ix, torch.where(use, scores.argmax(1), 0)]
        packed, valid = _pack(points, chosen)
        new_hidden = (
            hidden.gather(1, (~chosen).long().argsort(dim=1, stable=True)) & valid
        )
        return packed, valid, new_hidden

    def lengths(self, ctx, points, valid, hidden, lo):
        # Expose only anchors. Right-align the known suffix so the empty space
        # reveals available capacity but never the number of missing targets.
        pos = torch.arange(SLOTS, device=points.device)
        room = SLOTS - (valid & ~hidden).sum(1)
        gap = (pos >= lo[:, None]) & (pos < lo[:, None] + room[:, None])
        ix = torch.where(pos < lo[:, None], pos, pos - (~valid).sum(1, keepdim=True))
        x = points.gather(1, ix.clamp_min(0)[..., None].expand_as(points)).masked_fill(
            gap[..., None], 0
        )
        h = self.predictor(
            ctx, x, torch.ones_like(gap), gap, -2 * torch.ones_like(ctx.budget)
        )
        return self.length(h[:, 0]).masked_fill(
            torch.arange(SLOTS + 1, device=x.device) > room[:, None], -torch.inf
        )

    def completion_loss(
        self,
        batch: Examples,
        generator: torch.Generator,
        guide: bool,
        edit_generator: torch.Generator,
    ) -> Tensor:
        ctx, points, valid = batch[:3]
        n = valid.sum(1)

        def rand(*shape):
            return torch.rand(shape, device=points.device, generator=generator)

        lo = (rand(len(n)) * n).long()
        hi = lo + 1 + (rand(len(n)) * (n - lo)).long()
        pos = torch.arange(SLOTS, device=points.device)
        all_hidden = rand(len(n)) < 0.5
        lo = torch.where(all_hidden, 0, lo)
        hi = torch.where(all_hidden, n, hi)
        hidden = valid & (pos >= lo[:, None]) & (pos < hi[:, None])
        if guide:
            points, valid, hidden = self.improve(
                ctx, points, valid, hidden, edit_generator
            )
        size_loss = F.cross_entropy(
            self.lengths(ctx, points, valid, hidden, lo), hidden.sum(1)
        )
        pred = self.predict(ctx, points, valid, hidden)
        noise = pred.detach() + torch.randn(
            points.shape, device=points.device, generator=generator
        )
        t = rand(len(n))
        x = torch.lerp(noise, points, t[:, None, None])
        v = self.flow(ctx, torch.where(hidden[..., None], x, points), valid, hidden, t)
        per_point = ((pred - points).square() + (v - (points - noise)).square()).mean(
            -1
        )
        return size_loss + (per_point * hidden).sum() / hidden.sum().clamp_min(1)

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
    def load(cls, path: Path) -> "TrajectoryJEPA":
        data = load_weights(path)
        net = data["net"]
        model = cls(
            net["mean"],
            net["scale"],
            int(data["actions"]),
            int(data["width"]),
            int(data["depth"]),
        )
        return restore_weights(model, net)

    def _context(self, history, current, goal, remaining):
        if not 0 < remaining <= 1:
            raise ValueError("remaining must be a fraction in (0,1]")
        device = self.mean.device

        def tensor(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

        h = self.mean.new_zeros(1, PAST, len(self.mean) + self.actions)
        rows = history_rows(np.array([0]), np.array([len(history)]))[0]
        past = [history[i] for i in rows if i >= 0]
        for i, (z, a) in enumerate(past, PAST - len(past)):
            h[0, i] = torch.cat((self.normalize(tensor(z)), tensor(a)))
        present = torch.arange(PAST, device=device)[None] >= PAST - len(past)
        ctx = Context(
            h,
            present,
            self.normalize(tensor(current))[None],
            self.normalize(tensor(goal))[None],
            tensor([remaining]),
        )
        return ctx

    def route_inputs(self, history, current, goal, remaining, alternatives):
        """Pack complete instructions identically for execution learning and scoring."""
        if not alternatives or any(len(r) > SLOTS for r in alternatives):
            raise ValueError("expected one or more routes within capacity")
        ctx = self._context(history, current, goal, remaining).repeat(len(alternatives))
        x = self.mean.new_zeros(len(alternatives), SLOTS, len(self.mean))
        valid = torch.zeros(x.shape[:2], device=x.device, dtype=torch.bool)
        for i, route in enumerate(alternatives):
            if route:
                x[i, : len(route)] = self.normalize(x.new_tensor(np.stack(route)))
                valid[i, : len(route)] = True
        return ctx, x, valid

    @torch.no_grad()
    def score(
        self,
        history: list[tuple[np.ndarray, np.ndarray]],
        current: np.ndarray,
        goal: np.ndarray,
        remaining: float,
        alternatives: list[tuple[np.ndarray, ...]],
    ) -> np.ndarray:
        """Score complete ordered alternatives, including () for direct pursuit."""
        ctx, x, valid = self.route_inputs(
            history, current, goal, remaining, alternatives
        )
        return self.logits(ctx, x, valid).sigmoid().cpu().numpy()

    @torch.no_grad()
    def plan(
        self,
        history: list[tuple[np.ndarray, np.ndarray]],
        current: np.ndarray,
        goal: np.ndarray,
        remaining: float,
        *,
        seed: int,
        prefix: tuple = (),
        suffix: tuple = (),
        draws: int = 2,
        steps: int = 8,
    ) -> Plan:
        """Fill one variable-length gap between immutable future anchors.
        History contains public (latent before action, action) pairs only.
        """
        room = SLOTS - len(prefix) - len(suffix)
        if room < 0 or not 0 < remaining <= 1 or min(draws, steps) < 1:
            raise ValueError("invalid anchor count, remaining budget, draws or steps")
        device = self.mean.device
        ctx = self._context(history, current, goal, remaining)

        def tensor(x):
            return self.mean.new_tensor(np.asarray(x))

        generator = torch.Generator(device=device).manual_seed(seed)
        counts = list(range(room + 1))
        if room and draws > 1:
            anchors = self.mean.new_zeros(1, SLOTS, len(self.mean))
            if prefix or suffix:
                anchors[0, : SLOTS - room] = self.normalize(tensor((*prefix, *suffix)))
            valid = torch.arange(SLOTS, device=device)[None] < SLOTS - room
            logits = self.lengths(
                ctx,
                anchors,
                valid,
                torch.zeros_like(valid),
                torch.tensor([len(prefix)], device=device),
            )
            # Cover every length and use the learned proposal for extra nonempty draws.
            counts.extend(
                (
                    1
                    + torch.multinomial(
                        logits[0, 1 : room + 1].softmax(0),
                        room * (draws - 1),
                        replacement=True,
                        generator=generator,
                    )
                ).tolist()
            )
        sizes = torch.tensor(counts, device=device)[:, None]
        ctx = ctx.repeat(len(counts))
        pos = torch.arange(SLOTS, device=device)[None]
        hidden = (pos >= len(prefix)) & (pos < len(prefix) + sizes)
        valid = pos < sizes + len(prefix) + len(suffix)
        x = self.mean.new_zeros(len(counts), SLOTS, len(self.mean))
        if prefix:
            x[:, : len(prefix)] = self.normalize(tensor(prefix))
        if suffix:
            x[
                torch.arange(len(counts), device=device)[:, None],
                len(prefix) + sizes + pos[:, : len(suffix)],
            ] = self.normalize(tensor(suffix))
        noise = self.predict(ctx, x, valid, hidden) + torch.randn(
            x.shape, device=device, generator=generator
        )
        x = torch.where(hidden[..., None], noise, x)
        for i in range(steps):
            v = self.flow(ctx, x, valid, hidden, torch.full_like(ctx.budget, i / steps))
            x = torch.where(hidden[..., None], x + v / steps, x)
        scores = self.logits(ctx, x, valid).sigmoid().cpu().numpy()
        decoded = (x * self.scale + self.mean).cpu().numpy()
        routes = [
            Route(goal, (*prefix, *row[len(prefix) : len(prefix) + k], *suffix))
            for row, k in zip(decoded, counts)
        ]
        return Plan(routes, scores)


@torch.no_grad()
def diagnostics(model: TrajectoryJEPA, table: Table) -> dict:
    model.eval()
    b = table.get(
        torch.arange(min(512, len(table.rows["now"])), device=model.mean.device)
    )
    p = model.logits(b.context, b.points, b.valid).sigmoid()
    shifted = model.logits(b.context, b.points.roll(1, 0), b.valid.roll(1, 0)).sigmoid()
    j = table.get(table.positive[:512], completion=True)
    hidden = j.valid
    pred = model.predict(j.context, j.points, j.valid, hidden)
    loss = (pred - j.points).square().mean(-1)
    return dict(
        brier=float((p - b.hit.float()).square().mean()),
        hit_rate=float(b.hit.float().mean()),
        mean_score=float(p.mean()),
        shuffled_brier=float((shifted - b.hit.float()).square().mean()),
        masked_points=int(hidden.sum()),
        masked_mse=float(loss[hidden].mean()) if hidden.any() else None,
    )


def fit(
    model: TrajectoryJEPA,
    train: Table,
    val: Table,
    *,
    updates: int,
    batch_size: int,
    seed: int,
    guided: bool,
) -> dict:
    """Fit joint outcome and masked prediction, then distill whole-route choices."""
    generator = torch.Generator(device=model.mean.device).manual_seed(seed)
    # Separate streams and gradient clipping keep the critic identical across
    # imitation and guidance comparisons.
    edits = torch.Generator(device=model.mean.device).manual_seed(seed ^ 73)
    sampling = torch.Generator(device=model.mean.device).manual_seed(seed ^ 42)
    critic = list(model.critic.parameters()) + list(model.value.parameters())
    actor = [p for p in model.parameters() if all(p is not c for c in critic)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    def draw(count):
        return torch.randint(
            count, (batch_size,), generator=sampling, device=model.mean.device
        )

    report = {"initial": diagnostics(model, val)}
    model.train()
    for step in range(updates):
        guide = guided and step >= updates // 2
        b = train.get(draw(len(train.rows["now"])))
        logits = model.logits(b.context, b.points, b.valid)
        value_loss = F.binary_cross_entropy_with_logits(logits, b.hit.float())
        positive = train.get(train.positive[draw(len(train.positive))], completion=True)
        completion = model.completion_loss(positive, generator, guide, edits)
        loss = value_loss + completion
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor, 1.0, error_if_nonfinite=True)
        nn.utils.clip_grad_norm_(critic, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == updates // 2 - 1:
            report["midpoint"] = diagnostics(model, val)
            model.train()
    report["final"] = diagnostics(model, val)
    return report
