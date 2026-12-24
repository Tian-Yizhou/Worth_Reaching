"""Budget-conditioned option value learned from hindsight options in an archive.

An option pursues a latent `z` for at most `k` actions. Every archive segment from
`s_t` to `s_{t+k}` is an option that pursued `z = enc(s_{t+k})`, and the encoded terminal
goal is the option `z = enc(g)` pursued for the whole remaining budget. Terminal goals
are relabeled from the same trajectory or drawn from other trajectories.

`Q(s, g, z, k, b, λ)` and `V(s, g, b, λ)` are fitted on frozen latent features with
in-sample semi-Markov backups, as in implicit Q-learning. If the goal is first reached
after `d` actions within the segment and the budget, the target is `1 − λd`. If the
budget is spent first, it is `−λb`. Otherwise it is `−λk + V(s_{t+k}, g, b − k, λ)`, with
`V` clipped to the range any return can take, `[−λ(b − k), 1 − λ]`. The backups have no
discount, so without the clip each backup adds the upper expectile's bias to the last
and values grow with the number of backups a budget spans. `V`
is an upper expectile of the target network's `Q` over the options the archive pursued
from the same state, which avoids maximizing over candidates nobody tried. The time
cost `λ` is an input sampled during training, so one value serves every setting.

Several heads, each trained on a bootstrap mask of every batch, give a spread that the
planner uses as its switching margin and to rank candidates by a quantile.

The upper expectile assumes that any option the archive pursued can be pursued again
with the same outcome. That holds for actions but not for latent options run by an
imperfect executor, so `V` is the demonstrator's value: a prior. Online correction can
split off a posterior `V`, initialized from the prior, which is then frozen. The
posterior is the mean of the target network's `Q` over the options the planner chose by
value from the same state, so it is the planner's own value; random explorations and
the archive train `Q` only. Every backup then bootstraps from the posterior, archive
options included, whose remaining optimism is that the executor arrives where the
demonstrator did.

With `goal_head`, the terminal goal has its own value `G(s, g, b, λ)`: the return of
pursuing the encoded goal uninterrupted for the whole remaining budget, `1 − λd` if the
goal is first reached after `d` actions and `−λb` otherwise. Its targets are outcomes,
never bootstraps. Offline they come from the archive's goal options that the archive
shows to the end (the demonstrator's outcome, a prior); online only from goal trials,
in which the executor itself pursued the goal from a state it reached, at a reset or
at a state restored during training. A subgoal's backup continues with
`max(V, G)` at its landing (`continuation = "max"`): once there, the planner can always
pursue the goal, so a subgoal that makes the goal reachable gains the goal's value.
`"v"` continues with `V` alone and `"goal"` with `G` alone, the return of pursuing the
goal straight from the landing, which outcomes ground but which values no second
subgoal. The planner ranks the goal
candidate by `G`.

`"policy"` replaces the expectile and posterior `V` by policy iteration. `V` is the value
of one planner, fitted on that planner's own returns, never on a maximum over options.
Generation 0 is direct pursuit, so offline `V` fits the same goal outcomes as `G`. Each
online round, the planner that ranks options by the current `Q` plays greedy episodes;
`V` is refitted on their Monte Carlo returns (`returns`, every few states, latest round
only), and `Q(s, z, k) = −λk + V(landing)` then values each option as "pursue `z`, then
continue as that planner". The next round's planner improves on it in turn, so chains of
subgoals grow one generation at a time, and selection bias enters at decisions but never
into the value's targets. Returns are relabeled for every sampled time cost, although
the planner played at one.
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from worth_reaching.data.trajectory_windows import (
    ContinuousTrajectories,
    query_offsets,
)
from worth_reaching.models.gcivl import accept_flat_keys, layer_norm_mlp
from worth_reaching.models.training import restore_weights, tensor, train_stage

Reached = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""Vectorized terminal success predicate on observations and goals."""

NEVER = np.iinfo(np.int32).max
CONTINUATIONS = ("max", "v", "goal", "policy")
# Value settings added later, as earlier runs had them, to compare saved recipes.
LEGACY_VALUE = {"slots": 0, "pool_width": 64, "goal_head": False, "continuation": "max"}


@dataclass(frozen=True, slots=True)
class OptionValueConfig:
    updates: int = 200_000
    batch_size: int = 1024
    width: int = 512
    depth: int = 3
    heads: int = 4
    learning_rate: float = 3e-4
    expectile: float = 0.7
    tau: float = 0.005
    time_costs: tuple[float, ...] = (0.0, 0.0005, 0.001, 0.002)
    """Per-action costs sampled during training; the planner picks one."""
    options: int = 1_000_000
    """Hindsight options labeled before training."""
    goal_option_share: float = 0.25
    """Share of options that pursue the relabeled terminal goal itself."""
    random_goal_share: float = 0.2
    """Share of terminal goals drawn from another trajectory."""
    bootstrap: float = 0.8
    """Probability that a head trains on a given row."""
    slots: int = 0
    """Pool slot-structured latents (state, goal, candidate) by attention before each
    head's MLP; 0 feeds them flat."""
    pool_width: int = 64
    goal_head: bool = False
    """Value the terminal goal with its own head G, fitted on outcomes only."""
    continuation: str = "max"
    """With the goal head, what a subgoal's backup continues with at its landing:
    "max" for max(V, G), "v" for V, "goal" for G, "policy" for V fitted on the planner's
    own returns (policy iteration)."""

    def __post_init__(self) -> None:
        if (
            min(self.updates, self.batch_size, self.width, self.depth, self.options) < 1
            or self.heads < 2
            or self.learning_rate <= 0
            or not 0 < self.expectile < 1
            or not 0 < self.tau <= 1
            or not self.time_costs
            or min(self.time_costs) < 0
            or not 0 <= self.goal_option_share < 1
            or not 0 <= self.random_goal_share < 1
            or not 0 < self.bootstrap <= 1
            or self.continuation not in CONTINUATIONS
            or (self.continuation != "max" and not self.goal_head)
        ):
            raise ValueError(
                "Use positive sizes, at least two heads, rates in (0, 1), "
                "non-negative time costs and a continuation other than max only "
                "with the goal head"
            )


@dataclass(frozen=True, slots=True)
class HindsightOptions:
    """Labeled options: archive rows, duration, budget, goal row and first arrival."""

    starts: np.ndarray
    targets: np.ndarray
    """The row whose encoding is the pursued latent: the landing or the goal."""
    durations: np.ndarray
    budgets: np.ndarray
    goals: np.ndarray
    first: np.ndarray
    """Actions until the goal was first reached within the segment, or NEVER."""


def label_options(
    archive: ContinuousTrajectories,
    reached: Reached,
    size: int,
    *,
    max_budget: int,
    max_horizon: int,
    queries: int,
    config: OptionValueConfig,
    rng: np.random.Generator,
    chunk: int = 512,
) -> HindsightOptions:
    """Sample options whose durations follow the world model's query offsets."""
    lengths = archive.episode_lengths
    begins = archive.ends - lengths
    eligible = np.flatnonzero(lengths >= 1)
    episodes = rng.choice(eligible, size=size)
    first_row, end = begins[episodes], archive.ends[episodes]
    starts = rng.integers(first_row, end)
    available = end - starts
    budgets = rng.integers(1, max_budget + 1, size=size)
    # Hindsight goals up to twice the budget ahead give both successes and failures.
    reach = np.minimum(available, 2 * budgets)
    goals = starts + rng.integers(1, reach + 1)
    random = rng.random(size) < config.random_goal_share
    goals = np.where(random, rng.integers(len(archive.observations), size=size), goals)
    span = np.minimum(budgets, max_horizon)
    offsets = query_offsets(span, queries)
    slot = rng.integers(queries, size=size)
    durations = np.maximum(offsets[np.arange(size), slot], 1)
    goal_option = (rng.random(size) < config.goal_option_share) & ~random
    durations = np.where(goal_option, budgets, durations)
    durations = np.minimum(durations, available).astype(np.int32)
    first = np.full(size, NEVER, dtype=np.int32)
    observations = archive.observations
    for begin in range(0, size, chunk):
        part = slice(begin, begin + chunk)
        steps = int(durations[part].max())
        rows = starts[part, None] + np.arange(1, steps + 1)
        inside = np.arange(1, steps + 1) <= durations[part, None]
        rows = np.where(inside, rows, starts[part, None])
        goal = observations[goals[part]]
        hit = reached(
            observations[rows].reshape(-1, observations.shape[-1]),
            np.repeat(goal, steps, axis=0),
        ).reshape(len(rows), steps)
        hit &= inside
        any_hit = hit.any(axis=1)
        first[part] = np.where(any_hit, hit.argmax(axis=1) + 1, NEVER)
    return HindsightOptions(
        starts.astype(np.int64),
        np.where(goal_option, goals, starts + durations).astype(np.int64),
        durations,
        budgets.astype(np.int32),
        goals.astype(np.int64),
        first,
    )


@dataclass(frozen=True, slots=True)
class OptionAttempts:
    """Options the executor actually pursued, as frozen latents and outcomes.

    An option interrupted after `duration` actions is the option with that duration,
    since the executor acts on the latent alone.
    """

    states: np.ndarray
    goals: np.ndarray
    targets: np.ndarray
    landings: np.ndarray
    durations: np.ndarray
    budgets: np.ndarray
    first: np.ndarray
    chosen: np.ndarray
    """Whether the planner chose the option by value, rather than by exploration or a
    fixed rule; only these train the posterior V."""

    def __len__(self) -> int:
        return len(self.durations)

    @classmethod
    def concatenate(cls, parts: list["OptionAttempts"]) -> "OptionAttempts":
        return cls(
            *(
                np.concatenate([getattr(part, name) for part in parts])
                for name in cls.__slots__
            )
        )


@dataclass(frozen=True, slots=True)
class Returns:
    """Monte Carlo returns from states the executor reached, for the whole remaining
    budget: of uninterrupted pursuit of the encoded goal (goal trials, targets for G)
    or of a greedy planner (targets for V under policy iteration)."""

    states: np.ndarray
    goals: np.ndarray
    budgets: np.ndarray
    first: np.ndarray
    """Actions until the goal was first reached, or NEVER within the budget."""
    planner: np.ndarray
    """Whether the planner, rather than direct pursuit of the goal, acted."""

    def __len__(self) -> int:
        return len(self.budgets)

    def where(self, keep: np.ndarray) -> "Returns":
        return Returns(*(getattr(self, name)[keep] for name in Returns.__slots__))

    @classmethod
    def concatenate(cls, parts: list["Returns"]) -> "Returns":
        return cls(
            *(
                np.concatenate([getattr(part, name) for part in parts])
                for name in cls.__slots__
            )
        )


def goal_trials(
    encode: Callable[[np.ndarray], np.ndarray],
    trajectory: np.ndarray,
    goal: np.ndarray,
    first: int | None,
    budget: int,
    stride: int,
    *,
    planner: bool = False,
) -> Returns:
    """Every `stride`-th state of one uninterrupted goal pursuit, each a trial of its
    own: the executor acts on the state and the goal latent only, so the rest of the
    pursuit from step `t` is a pursuit started there with `budget − t` actions left.
    With `planner`, the returns of a greedy planner's episode at the same states, which
    approximate the planner started there (it also carries its current option).

    `trajectory[t]` is the observation after `t` actions and `first` the action count at
    the first success; states at or after the success are left out.
    """
    stop = len(trajectory) - 1 if first is None else first
    steps = np.arange(0, max(stop, 1), stride)
    steps = steps[steps < budget]
    return Returns(
        encode(trajectory[steps]),
        np.repeat(encode(goal[None]), len(steps), axis=0),
        (budget - steps).astype(np.int32),
        (np.full(len(steps), NEVER) if first is None else first - steps).astype(
            np.int32
        ),
        np.full(len(steps), planner),
    )


def outcome(first: Tensor, budget: Tensor, cost: Tensor, max_budget: int) -> Tensor:
    """The return of a pursuit run to its end: `1 − λd` at the first success after `d`
    actions, `−λb` if the budget `b` runs out first."""
    return torch.where(
        first <= budget,
        1 - cost * first.clamp_max(max_budget),
        -cost * budget,
    )


class LatentHead(nn.Module):
    """An MLP on `count` latents and some scalars, with the latents optionally pooled
    from their slots first."""

    def __init__(self, latent_size: int, count: int, scalars: int, config):
        super().__init__()
        self.sizes = (count * latent_size, scalars)
        self.count, self.latent_size = count, latent_size
        self.pool = None
        if config.slots:
            from worth_reaching.models.transformer import SlotPool

            self.pool = SlotPool(latent_size, config.slots, config.pool_width)
            latent_size = config.pool_width
        self.mlp = layer_norm_mlp(
            count * latent_size + scalars, config.width, 1, config.depth
        )
        accept_flat_keys(self)

    def forward(self, features: Tensor) -> Tensor:
        if self.pool is not None:
            latents, scalars = features.split(self.sizes, -1)
            latents = latents.unflatten(-1, (self.count, self.latent_size))
            features = torch.cat((self.pool(latents).flatten(-2), scalars), -1)
        return self.mlp(features)


class OptionValue(nn.Module):
    def __init__(self, latent_size: int, max_budget: int, config: OptionValueConfig):
        super().__init__()
        self.config, self.max_budget = config, max_budget
        self.q = nn.ModuleList(
            LatentHead(latent_size, 3, 3, config) for _ in range(config.heads)
        )
        self.v = nn.ModuleList(
            LatentHead(latent_size, 2, 2, config) for _ in range(config.heads)
        )
        self.q_target = deepcopy(self.q).requires_grad_(False)
        self.v_posterior: nn.ModuleList | None = None
        self.g: nn.ModuleList | None = None
        if config.goal_head:
            self.g = nn.ModuleList(
                LatentHead(latent_size, 2, 2, config) for _ in range(config.heads)
            )

    def split_posterior(self) -> "OptionValue":
        """Freeze V as the prior and continue a copy of it as the posterior."""
        if self.v_posterior is None:
            self.v_posterior = deepcopy(self.v)
            self.v.requires_grad_(False)
        return self

    def _scalars(self, *values: Tensor, cost: Tensor) -> Tensor:
        scaled = [value[..., None] / self.max_budget for value in values]
        return torch.cat((*scaled, cost[..., None] * self.max_budget), dim=-1)

    def option(self, state, goal, latent, duration, budget, cost, *, target=False):
        """Q for every head, shape (heads, batch)."""
        features = torch.cat(
            (state, goal, latent, self._scalars(duration, budget, cost=cost)), dim=-1
        )
        heads = self.q_target if target else self.q
        return torch.stack([head(features)[..., 0] for head in heads])

    def state(self, state, goal, budget, cost, *, prior=False):
        """V for every head, shape (heads, batch): the posterior once split, unless
        `prior`."""
        features = torch.cat((state, goal, self._scalars(budget, cost=cost)), dim=-1)
        heads = self.v if prior or self.v_posterior is None else self.v_posterior
        return torch.stack([head(features)[..., 0] for head in heads])

    def goal(self, state, goal, budget, cost):
        """G for every head, shape (heads, batch)."""
        features = torch.cat((state, goal, self._scalars(budget, cost=cost)), dim=-1)
        return torch.stack([head(features)[..., 0] for head in self.g])

    def continuation(self, state, goal, budget, cost):
        """What the planner can still expect after landing: V, G or max(V, G). Under
        policy iteration V is the planner's own value."""
        mode = self.config.continuation if self.g is not None else "v"
        if mode == "goal":
            return self.goal(state, goal, budget, cost)
        following = self.state(state, goal, budget, cost)
        if mode == "max":
            following = torch.maximum(following, self.goal(state, goal, budget, cost))
        return following

    @torch.no_grad()
    def goal_score(
        self, state: np.ndarray, goal: np.ndarray, budget: int, cost: float
    ) -> np.ndarray:
        """G of pursuing the goal from one state for the remaining budget, shape
        (heads,)."""
        return (
            self.goal(
                tensor(state[None]),
                tensor(goal[None]),
                tensor(np.full(1, budget)),
                tensor(np.full(1, cost)),
            )[:, 0]
            .numpy()
            .astype(np.float64)
        )

    @torch.no_grad()
    def hop_score(
        self, states: np.ndarray, goals: np.ndarray, budgets: np.ndarray
    ) -> np.ndarray:
        """G at time cost 0 of each (state, goal, budget) row: the probability of
        reaching the goal within the budget, shape (heads, rows)."""
        count = len(states)
        return (
            self.goal(
                tensor(states),
                tensor(goals),
                tensor(np.asarray(budgets, dtype=np.float32)),
                tensor(np.zeros(count)),
            )
            .clamp(0.0, 1.0)
            .numpy()
            .astype(np.float64)
        )

    @torch.no_grad()
    def score(
        self,
        state: np.ndarray,
        goal: np.ndarray,
        latents: np.ndarray,
        durations: np.ndarray,
        budget: int,
        cost: float,
    ) -> np.ndarray:
        """Q of each candidate option from one state, shape (heads, candidates)."""
        count = len(latents)
        return (
            self.option(
                tensor(np.broadcast_to(state, (count, state.size))),
                tensor(np.broadcast_to(goal, (count, goal.size))),
                tensor(latents),
                tensor(durations),
                tensor(np.full(count, budget)),
                tensor(np.full(count, cost)),
            )
            .numpy()
            .astype(np.float64)
        )

    @torch.no_grad()
    def state_score(
        self, states: np.ndarray, goal: np.ndarray, budget: int, cost: float
    ) -> np.ndarray:
        """V of each latent state toward one goal, shape (heads, states)."""
        count = len(states)
        return (
            self.state(
                tensor(states),
                tensor(np.broadcast_to(goal, (count, goal.size))),
                tensor(np.full(count, budget)),
                tensor(np.full(count, cost)),
            )
            .numpy()
            .astype(np.float64)
        )

    @torch.no_grad()
    def update_target(self) -> None:
        for target, online in zip(
            self.q_target.parameters(), self.q.parameters(), strict=True
        ):
            target.lerp_(online, self.config.tau)


@dataclass(frozen=True)
class OptionBatches:
    options: HindsightOptions
    latents: np.ndarray
    """Frozen encodings aligned with the archive rows."""
    config: OptionValueConfig
    seed: tuple[int, ...]
    attempts: OptionAttempts | None = None
    online_share: float = 0.0
    """Share of each batch drawn from the executor's attempts."""
    trials: Returns | None = None
    """Goal trials; when given, they alone fit G."""
    returns: Returns | None = None
    """Under policy iteration, the planner's returns that fit V; until there are any,
    V fits G's rows (generation 0 is direct pursuit)."""

    @staticmethod
    def _rows(returns: Returns, rng, size: int) -> list[np.ndarray]:
        picked = rng.integers(len(returns), size=size)
        return [
            returns.states[picked],
            returns.goals[picked],
            returns.budgets[picked],
            returns.first[picked],
            np.ones(size, dtype=bool),
        ]

    def _goal_rows(self, rng, size: int) -> list[np.ndarray]:
        """Rows that fit G: goal trials, or else the archive goal options that run to
        their outcome (reached, or the whole budget shown)."""
        if self.trials is not None and len(self.trials):
            return self._rows(self.trials, rng, size)
        options = self.options
        whole = (options.targets == options.goals) & (
            (options.durations >= options.budgets)
            | (options.first <= options.durations)
        )
        rows = np.flatnonzero(whole)
        if not len(rows):
            empty = np.zeros(size, dtype=np.int64)
            return [
                self.latents[empty],
                self.latents[empty],
                np.ones(size, dtype=np.int32),
                np.full(size, NEVER, dtype=np.int32),
                np.zeros(size, dtype=bool),
            ]
        rows = rows[rng.integers(len(rows), size=size)]
        return [
            self.latents[options.starts[rows]],
            self.latents[options.goals[rows]],
            options.budgets[rows],
            options.first[rows],
            np.ones(size, dtype=bool),
        ]

    def __call__(self, step: int):
        rng = np.random.default_rng([*self.seed, step])
        options, config = self.options, self.config
        size = config.batch_size
        online = round(size * self.online_share) if self.attempts else 0
        rows = rng.integers(len(options.starts), size=size - online)
        start, duration = options.starts[rows], options.durations[rows]
        columns = [
            self.latents[start],
            self.latents[options.goals[rows]],
            self.latents[options.targets[rows]],
            self.latents[start + duration],
            duration,
            options.budgets[rows],
            options.first[rows],
            np.zeros(len(rows), dtype=bool),
        ]
        if online:
            attempts = self.attempts
            picked = rng.integers(len(attempts), size=online)
            extra = [
                attempts.states,
                attempts.goals,
                attempts.targets,
                attempts.landings,
                attempts.durations,
                attempts.budgets,
                attempts.first,
                attempts.chosen,
            ]
            columns = [
                np.concatenate((column, values[picked]))
                for column, values in zip(columns, extra, strict=True)
            ]
        costs = np.asarray(config.time_costs, dtype=np.float32)
        cost = costs[rng.integers(len(costs), size=size)]
        mask = rng.random((size, config.heads)) < config.bootstrap
        if config.goal_head:
            goal_rows = self._goal_rows(rng, size)
            columns += goal_rows
        if config.continuation == "policy":
            returns = self.returns
            columns += (
                self._rows(returns, rng, size)
                if returns is not None and len(returns)
                else goal_rows
            )
        return (
            *(tensor(np.asarray(column)) for column in columns),
            tensor(cost),
            torch.as_tensor(mask),
        )


def option_value_loss(model: OptionValue, batch):
    state, goal, latent, landing, duration, budget, first, chosen = batch[:8]
    cost, mask = batch[-2:]
    config = model.config
    model.update_target()
    arrived = first <= torch.minimum(duration, budget)
    expired = budget <= duration
    with torch.no_grad():
        left = (budget - duration).clamp_min(0)
        following = model.continuation(landing, goal, left, cost)
        # The goal is reached at least one action after landing, or the budget runs out.
        following = torch.minimum(torch.maximum(following, -cost * left), 1 - cost)
        target = torch.where(
            arrived,
            1 - cost * first.clamp_max(model.max_budget),
            torch.where(expired, -cost * budget, -cost * duration + following),
        )
        anchor = model.option(state, goal, latent, duration, budget, cost, target=True)
    q = model.option(state, goal, latent, duration, budget, cost)
    if config.continuation == "policy":
        # V is the value of one planner: the mean of its own returns.
        own_state, own_goal, own_budget, own_first, own_valid = batch[13:18]
        values = model.state(own_state, own_goal, own_budget, cost)
        own = outcome(own_first, own_budget, cost, model.max_budget)
        state_error, state_mask = values - own, mask & own_valid.bool()[:, None]
    elif model.v_posterior is None:
        values = model.state(state, goal, budget, cost)
        weight = torch.where(anchor >= values, config.expectile, 1 - config.expectile)
        state_error, state_mask = weight.detach().sqrt() * (anchor - values), mask
    else:
        # The posterior is the mean over the planner's own choices.
        values = model.state(state, goal, budget, cost)
        state_error, state_mask = anchor - values, mask & chosen.bool()[:, None]
    # Rows lead so that the trainer's per-row validity broadcasts over the heads.
    terms = ((q - target).T, mask), (state_error.T, state_mask)
    if model.g is None:
        return terms
    goal_state, goal_goal, goal_budget, goal_first, goal_valid = batch[8:13]
    returned = outcome(goal_first, goal_budget, cost, model.max_budget)
    g = model.goal(goal_state, goal_goal, goal_budget, cost)
    return (*terms, ((g - returned).T, mask & goal_valid.bool()[:, None]))


def restore_option_value(
    latent_size: int, max_budget: int, config: OptionValueConfig, values: dict
) -> OptionValue:
    """Restore saved weights, with the posterior V if they hold one."""
    model = OptionValue(latent_size, max_budget, config)
    if any(name.startswith("v_posterior.") for name in values):
        model.split_posterior()
    return restore_weights(model, values)


@torch.no_grad()
def value_range(
    model: OptionValue,
    options: HindsightOptions,
    latents: np.ndarray,
    cost: float,
    *,
    size: int = 8192,
    seed: int = 0,
) -> dict:
    """Quantiles of Q on labeled options, which no return can push outside [-1, 1]."""
    batch = OptionBatches(
        options, latents, replace(model.config, batch_size=size), (seed, 960)
    )(0)
    state, goal, latent, _, duration, budget, *_ = batch
    q = model.option(
        state, goal, latent, duration, budget, torch.full((size,), cost)
    ).mean(0)
    goal_rows = (latent == goal).all(-1)
    quantiles = (0.0, 0.01, 0.5, 0.99, 1.0)

    def summary(values):
        return np.quantile(values.numpy(), quantiles).round(4).tolist()

    result = {
        "quantiles": list(quantiles),
        "all": summary(q),
        "goal_options": summary(q[goal_rows]),
        "subgoal_options": summary(q[~goal_rows]),
    }
    if model.g is not None and bool(goal_rows.any()):
        g = model.goal(
            state[goal_rows],
            goal[goal_rows],
            budget[goal_rows],
            torch.full((int(goal_rows.sum()),), cost),
        ).mean(0)
        result["goal_head"] = summary(g)
    return result


def fit_option_value(
    options: HindsightOptions,
    latents: np.ndarray,
    max_budget: int,
    config: OptionValueConfig,
    *,
    seed: int,
    out: Path,
    attempts: OptionAttempts | None = None,
    online_share: float = 0.0,
    model: OptionValue | None = None,
    updates: int | None = None,
    trials: Returns | None = None,
    returns: Returns | None = None,
) -> OptionValue:
    """Fit from hindsight options, or continue `model` with the executor's attempts,
    goal trials and, under policy iteration, the planner's returns."""
    torch.manual_seed(seed)
    if model is None:
        model = OptionValue(latents.shape[-1], max_budget, config)
    return train_stage(
        model.train(),
        OptionBatches(
            options,
            latents,
            config,
            (seed, 950),
            attempts,
            online_share,
            trials,
            returns,
        ),
        option_value_loss,
        steps=config.updates if updates is None else updates,
        learning_rate=config.learning_rate,
        out=out,
        checkpoint_every=10_000,
    )
