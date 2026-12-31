"""Candidate subgoals generated from play, and their budgeted value to a goal.

Play is not segmented. Every state of every demonstration is a possible subgoal, a cube
held in the air included; no rule says how many changes make one step or which states
are key. A conditional flow, `SuccessorFlow`, learns from all demonstrations which
states can come later, given the subgoals before (the history, and during planning the
chain planned so far), the current state and a goal. Its samples are the current
state's out-edges. Which of them are key for a goal, and how far apart a chain's nodes
are, is the value's decision.

The latent decides what, the state space how. The flow works on observations, where a
cube's position is an explicit coordinate; its samples are encoded by the frozen
encoder (`TensorEncoder`) for the region test, the duration, the value and the route
executor. A candidate can place a cube where the goal wants it although no
demonstration put it there: the flow learns how later states relate to the goal, and no
relation is written by hand. (A flow on the 48-dimensional latent could not: with the
true next key state as the goal, 2% of its samples fell in that state's region.)

Training pairs are a state and a state some actions later in its demonstration, the
distance log-uniform from one action to the demonstration's end (at most the action
limit), so that near and far candidates are both learned. The flow's context holds
states before the current one at gaps drawn the same way, as the subgoals a chain has
passed.

`fit_successor_value` learns which candidates bring final success within the budget
closer. V(z, g, b) = E[gamma^T 1(T <= b)] by value iteration: a state in the goal's
region succeeds; otherwise it is the best, over the demonstration's own later state and
the flow's samples, of gamma^D V(n, g, b - D), with D the learned duration. A state
every successful way passes through (unlocking before opening) keeps its value; a
dance that only delays success loses to the candidates that skip it.

`StepDuration` D(z, n): the fastest share of the action limit in which demonstrations go
from z's region to n, a low expectile across demonstrations (play in between only
lengthens a demonstration).

Goals are later states of the same demonstration or any state, often replaced by a
state of another demonstration in its region, so that what the success test ignores
cannot identify it. Region-mates are mined for a random pool of states (`POOL`), for
computation; goals are moved to the next pooled state of their demonstration.

Hand-set: `HISTORY` (states the flow reads), the log-uniform distances, `POOL`, network
sizes, flow steps, samples per backup, gamma, the duration expectile, goal shares,
update counts.
"""

import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from worth_reaching.models.region_graph import (
    REACH_EXPECTILE,
    Duration,
    TimeConfig,
    TimeValue,
    _expectile,
    _init,
    _swap,
)
from worth_reaching.models.transformer import sinusoid

HISTORY = 4
"""States the flow reads: the current one and up to three subgoals before it."""
POOL = 50_000
"""States for which region-mates are mined (goals and duration starts)."""
FLOW_STEPS = 12
CHECKPOINTS = 40
"""Validation checkpoints of the flow."""


class SuccessorFlow(nn.Module):
    """p(later state | subgoals so far, current state, goal) as a conditional flow on
    the change from the current state, on observations of `size` coordinates."""

    def __init__(
        self,
        size: int,
        history: int = HISTORY,
        width: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.size, self.history, self.width = size, history, width
        self.dropout = dropout

        def layer(inputs):
            return [
                nn.Linear(inputs, width),
                nn.GELU(),
                nn.LayerNorm(width),
                nn.Dropout(dropout),
            ]

        self.condition = nn.Sequential(
            *layer(history * (size + 1) + size), *layer(width)
        )
        self.velocity = nn.Sequential(
            *layer(size + width + 64),
            *layer(width),
            *layer(width),
            nn.Linear(width, size),
        )
        for name in ("mean", "std", "change_mean", "change_std"):
            init = torch.ones if "std" in name else torch.zeros
            self.register_buffer(name, init(size))

    def _condition(self, context, present, goal):
        """`context` (B, H, L) oldest first, the current state last; `present`
        (B, H) marks the real entries."""
        x = (context - self.mean) / self.std * present[..., None]
        x = torch.cat((x, present[..., None]), -1).flatten(1)
        g = (goal - self.mean) / self.std
        return self.condition(torch.cat((x, g), -1))

    def _velocity(self, x, t, c):
        return self.velocity(torch.cat((x, c, sinusoid(t, 64)), -1))

    def loss(self, context, present, goal, target) -> torch.Tensor:
        change = (target - context[:, -1] - self.change_mean) / self.change_std
        noise = torch.randn_like(change)
        t = torch.rand(len(change), device=change.device)
        x = noise + t[:, None] * (change - noise)
        v = self._velocity(x, t, self._condition(context, present, goal))
        return ((v - (change - noise)) ** 2).mean()

    @torch.no_grad()
    def sample(self, context, present, goal, count: int, generator=None):
        """`count` successors of each row: (B, count, L)."""
        b = len(context)
        c = self._condition(context, present, goal).repeat_interleave(count, 0)
        x = torch.randn(b * count, self.size, device=c.device, generator=generator)
        for i in range(FLOW_STEPS):
            t = torch.full((len(x),), i / FLOW_STEPS, device=c.device)
            x = x + self._velocity(x, t, c) / FLOW_STEPS
        change = x * self.change_std + self.change_mean
        return context[:, -1].repeat_interleave(count, 0).add(change).view(b, count, -1)

    def log_density(self, context, present, goal, points) -> torch.Tensor:
        """log p(each of `points` | one context and goal), up to a constant shared by
        all points: the probability-flow ODE run backwards with the sampler's steps and
        the exact divergence. `context` (1, H, L), `points` (N, L)."""
        from torch.func import jacrev, vmap

        n = len(points)
        c = self._condition(context, present, goal).expand(n, -1)
        x = (points - context[:, -1] - self.change_mean) / self.change_std

        def velocity(xi, ti, ci):
            return self._velocity(xi[None], ti[None], ci[None])[0]

        divergence = torch.zeros(n, device=x.device)
        with torch.no_grad():
            for i in reversed(range(FLOW_STEPS)):
                t = torch.full((n,), i / FLOW_STEPS, device=x.device)
                jacobian = vmap(jacrev(velocity))(x, t, c)
                divergence += jacobian.diagonal(dim1=-2, dim2=-1).sum(-1) / FLOW_STEPS
                x = x - self._velocity(x, t, c) / FLOW_STEPS
        return -0.5 * (x**2).sum(-1) - divergence


class TensorEncoder:
    """The frozen observation encoder on tensors, on one device."""

    def __init__(self, encoder, device: str = "cpu"):
        self.codec = copy.deepcopy(encoder.codec).to(device).eval()
        self.mean = torch.as_tensor(encoder.mean, dtype=torch.float32, device=device)
        self.scale = torch.as_tensor(encoder.scale, dtype=torch.float32, device=device)

    @torch.no_grad()
    def __call__(self, observations: torch.Tensor) -> torch.Tensor:
        return self.codec.encode((observations - self.mean) / self.scale)


class Play:
    """Every state of the demonstrations, flattened in order, with each row's
    demonstration bounds. Nothing is segmented: every row is a possible subgoal."""

    def __init__(self, ends: np.ndarray):
        ends = np.asarray(ends, dtype=np.int64)
        begins = np.r_[0, ends[:-1] + 1]
        self.size = int(ends[-1]) + 1
        episode = np.searchsorted(ends, np.arange(self.size))
        self.first, self.last = begins[episode], ends[episode]
        self.movable = np.flatnonzero(np.arange(self.size) < self.last)
        """Rows with a later state in their demonstration."""


def ahead(most: np.ndarray, rng) -> np.ndarray:
    """Distances in actions, log-uniform integers from 1 to `most` (each at least 1)."""
    most = np.maximum(np.asarray(most, dtype=np.int64), 1)
    d = np.floor(np.exp(rng.random(len(most)) * np.log(most + 1))).astype(np.int64)
    return np.clip(d, 1, most)


def later(play: Play, rows: np.ndarray, limit: int, rng) -> np.ndarray:
    """A later state of each row's demonstration (rows must be movable)."""
    return rows + ahead(np.minimum(limit, play.last[rows] - rows), rng)


def contexts(play: Play, rows: np.ndarray, rng, limit: int, history: int = HISTORY):
    """Each row's context, oldest first and the row last: earlier states at
    log-uniform gaps, as the subgoals a chain passed; entries before the
    demonstration's start are absent."""
    index = np.repeat(rows[:, None], history, 1)
    present = np.ones(index.shape, dtype=bool)
    current = rows.copy()
    for k in range(history - 2, -1, -1):
        current = current - ahead(np.full(len(rows), limit), rng)
        present[:, k] = current >= play.first[rows]
        index[:, k] = np.where(present[:, k], current, rows)
    return index, present


@dataclass
class Mates:
    """Region-mates of a random pool of states: `pool` sorted rows, `rows` (P, K)."""

    pool: np.ndarray
    rows: np.ndarray

    def goals(self, play: Play, goals: np.ndarray, rng, share: float) -> np.ndarray:
        """Move each goal to the next pooled state of its demonstration, where one
        exists, and replace it by one of its region-mates with this share."""
        j = np.minimum(np.searchsorted(self.pool, goals), len(self.pool) - 1)
        moved = self.pool[j]
        ok = (moved >= goals) & (moved <= play.last[goals])
        goals = np.where(ok, moved, goals)
        mates = np.where(ok[:, None], self.rows[j], -1)
        return _swap(goals, mates, rng, share)


def goal_rows(play, rows, rng, limit, shares, mates: Mates | None, mate_share):
    """With shares (current, future): the row itself, a later state of its
    demonstration (the row itself included), or any state; often a region-mate."""
    u = rng.random(len(rows))
    room = np.minimum(limit, play.last[rows] - rows)
    ahead_rows = rows + ahead(room + 1, rng) - 1
    anywhere = rng.integers(0, play.size, len(rows))
    goals = np.where(u < sum(shares), ahead_rows, anywhere)
    if mates is not None:
        goals = mates.goals(play, goals, rng, mate_share)
    return np.where(u < shares[0], rows, goals)


@dataclass(frozen=True, slots=True)
class FlowConfig:
    updates: int = 16_000
    width: int = 512
    dropout: float = 0.2
    """With the update count, chosen by the loss on held-out demonstrations (without
    dropout, a flow on the latent memorized its training key states)."""
    batch_size: int = 1024
    learning_rate: float = 3e-4
    future_share: float = 0.7
    """Goals at or after the target state in its demonstration; the rest anywhere."""
    mate_share: float = 0.5


def fit_successor_flow(
    states: np.ndarray,
    play: Play,
    config: FlowConfig,
    limit: int,
    *,
    seed: int,
    device: str = "cpu",
    mates: Mates | None = None,
    validation: tuple[np.ndarray, Play] | None = None,
) -> tuple[SuccessorFlow, dict]:
    """`states` are the observations, rows as in `play`. With `validation`
    (observations, play), the weights with the lowest validation loss among
    `CHECKPOINTS` are kept."""
    torch.manual_seed(seed)
    model = SuccessorFlow(
        states.shape[1], width=config.width, dropout=config.dropout
    ).to(device)
    rng = np.random.default_rng([seed, 11])
    rows = rng.choice(play.movable, min(len(play.movable), 200_000))
    change = states[later(play, rows, limit, rng)] - states[rows]
    model.mean.copy_(torch.as_tensor(states.mean(0)))
    model.std.copy_(torch.as_tensor(states.std(0) + 1e-6))
    model.change_mean.copy_(torch.as_tensor(change.mean(0)))
    model.change_std.copy_(torch.as_tensor(change.std(0) + 1e-6))
    z = torch.as_tensor(states, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    shares = (0.0, config.future_share)

    def batch(p: Play, zz, r, m):
        i = r.choice(p.movable, config.batch_size)
        target = later(p, i, limit, r)
        context, present = contexts(p, i, r, limit)
        goal = goal_rows(p, target, r, limit, shares, m, config.mate_share)
        return (
            zz[context],
            torch.as_tensor(present, dtype=torch.float32, device=device),
            zz[goal],
            zz[target],
        )

    history, best = [], (float("inf"), None, 0)
    for step in range(config.updates):
        model.train()
        loss = model.loss(*batch(play, z, rng, mates))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (
            validation is not None
            and (step + 1) % max(1, config.updates // CHECKPOINTS) == 0
        ):
            zv = torch.as_tensor(validation[0], dtype=torch.float32, device=device)
            vr = np.random.default_rng([seed, 12])
            model.eval()
            with torch.no_grad():
                val = float(
                    np.mean(
                        [
                            model.loss(*batch(validation[1], zv, vr, None)).item()
                            for _ in range(4)
                        ]
                    )
                )
            history.append(dict(update=step + 1, train=loss.item(), val=val))
            if val < best[0]:
                best = (val, copy.deepcopy(model.state_dict()), step + 1)
    if best[1] is not None:
        model.load_state_dict(best[1])
    return model.eval(), dict(history=history, kept=best[2])


class StepDuration(Duration):
    """The fastest share of the action limit from z to a later state n (sigmoid)."""


def fit_step_duration(
    latents: np.ndarray,
    play: Play,
    limit: int,
    *,
    updates: int,
    seed: int,
    batch_size: int = 2048,
    device: str = "cpu",
    mates: Mates | None = None,
) -> StepDuration:
    """Low expectile of the actions from a state to a later one (log-uniform
    distances), as a share of `limit`; the start is often a region-mate."""
    torch.manual_seed(seed)
    model = _init(StepDuration(latents.shape[1]), latents, device)
    z = torch.as_tensor(latents, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = np.random.default_rng([seed, 13])
    starts = play.movable
    if mates is not None:
        starts = mates.pool[mates.pool < play.last[mates.pool]]
        index = np.searchsorted(mates.pool, starts)
    for _ in range(updates):
        k = rng.integers(0, len(starts), batch_size)
        a = starts[k]
        n = later(play, a, limit, rng)
        share = torch.as_tensor((n - a) / limit, dtype=torch.float32, device=device)
        if mates is not None:
            a = _swap(a, mates.rows[index[k]], rng, 0.5)
        pred = torch.sigmoid(model.logits(z[a], z[n]))
        loss = _expectile(share - pred, REACH_EXPECTILE)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def fit_successor_value(
    latents: np.ndarray,
    observations: np.ndarray,
    play: Play,
    success,
    config: TimeConfig,
    flow: SuccessorFlow,
    duration: StepDuration,
    limit: int,
    *,
    encode,
    seed: int,
    samples: int = 16,
    device: str = "cpu",
    mates: Mates | None = None,
    validation: tuple[np.ndarray, np.ndarray, Play] | None = None,
) -> tuple[TimeValue, dict]:
    """Value iteration over generated successors; see the module docstring. The flow
    samples observations from `observations`; `encode` maps them to latents."""
    torch.manual_seed(seed)
    model = _init(TimeValue(latents.shape[1], config), latents, device)
    target = TimeValue(latents.shape[1], config).to(device)
    target.load_state_dict(model.state_dict())
    target.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    rng = np.random.default_rng([seed, 14])
    flow, duration = flow.to(device), duration.to(device)
    z_all = torch.as_tensor(latents, dtype=torch.float32, device=device)
    x_all = torch.as_tensor(observations, dtype=torch.float32, device=device)
    log_gamma = float(np.log(config.gamma)) * limit
    shares = config.current_share, config.future_share

    def batch(p: Play, obs, z, x, r, m=None):
        rows = r.choice(p.movable, config.batch_size)
        t = goal_rows(p, rows, r, limit, shares, m, config.mate_share)
        context, present = contexts(p, rows, r, limit)
        done = torch.as_tensor(success(obs[rows], obs[t]), device=device)
        budget = torch.as_tensor(
            r.random(len(rows)), dtype=torch.float32, device=device
        )
        pres = torch.as_tensor(present, dtype=torch.float32, device=device)
        gen = flow.sample(x[context], pres, x[t], samples)
        gen = encode(gen.reshape(-1, gen.shape[-1])).view(len(rows), samples, -1)
        own = z[later(p, rows, limit, r)]
        succ = torch.cat((own[:, None], gen), 1)
        return z[rows], z[t], succ, done, budget

    def loss_of(m, zs, zg, succ, done, budget):
        b, w = succ.shape[:2]
        with torch.no_grad():
            zsw = zs[:, None].expand(-1, w, -1).reshape(b * w, -1)
            flat = succ.reshape(b * w, -1)
            d = (
                torch.sigmoid(duration.logits(zsw, flat))
                .view(b, w)
                .clamp(min=1 / limit)
            )
            rest = budget[:, None] - d
            zgw = zg[:, None].expand(-1, w, -1).reshape(b * w, -1)
            v = torch.sigmoid(target.logits(flat, zgw, rest.clamp(min=0).reshape(-1)))
            v = v.min(0).values.view(b, w) * torch.exp(log_gamma * d)
            v = torch.where(rest >= 0, v, torch.zeros_like(v))
            y = torch.where(done, torch.ones_like(budget), v.max(1).values)
        return sum(
            nn.functional.binary_cross_entropy_with_logits(row, y)
            for row in m.logits(zs, zg, budget)
        )

    history = []
    for step in range(config.updates):
        loss = loss_of(model, *batch(play, observations, z_all, x_all, rng, mates))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for p, q in zip(model.parameters(), target.parameters()):
                q.data.mul_(1 - config.target_rate).add_(config.target_rate * p.data)
        if validation is not None and (step + 1) % max(1, config.updates // 10) == 0:
            zv_np, ov, gv = validation
            zv = torch.as_tensor(zv_np, dtype=torch.float32, device=device)
            xv = torch.as_tensor(ov, dtype=torch.float32, device=device)
            vr = np.random.default_rng([seed, 15])
            with torch.no_grad():
                val = loss_of(model, *batch(gv, ov, zv, xv, vr)).item()
            history.append(dict(update=step + 1, train=loss.item(), val=val))
    return model.eval(), dict(history=history)


def save_successor(path: Path, flow, duration, value, limit: int) -> None:
    torch.save(
        dict(
            space="state",
            segmented=False,
            size=flow.size,
            latent_size=duration.latent_size,
            history=flow.history,
            width=flow.width,
            dropout=flow.dropout,
            flow=flow.state_dict(),
            duration=duration.state_dict(),
            value=value.state_dict(),
            config=asdict(value.config),
            limit=limit,
        ),
        path,
    )


def load_successor(path: Path, device: str = "cpu"):
    """The successor flow, step duration, budgeted value and action limit."""
    saved = torch.load(path, map_location=device, weights_only=False)
    if saved.get("space") != "state" or saved.get("segmented", True):
        raise ValueError(
            "a successor flow on the latent or on settled key states: retrain (it now"
            " works on observations of all states)"
        )
    n = saved["latent_size"]
    flow = SuccessorFlow(
        saved["size"], saved["history"], saved["width"], saved["dropout"]
    ).to(device)
    flow.load_state_dict(saved["flow"])
    duration = StepDuration(n).to(device)
    duration.load_state_dict(saved["duration"])
    value = TimeValue(n, TimeConfig(**saved["config"])).to(device)
    value.load_state_dict(saved["value"])
    return flow.eval(), duration.eval(), value.eval(), int(saved["limit"])
