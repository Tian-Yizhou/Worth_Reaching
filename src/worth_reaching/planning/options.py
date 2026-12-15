"""Choose, pursue and interrupt latent options with a budget-conditioned value.

At a decision the world model samples latent futures at each of its query offsets,
under the remaining budget and optionally under shorter ones, which adds faster
routes. Every sample at offset `k` is a candidate option "pursue `z` for at most `k`
actions", and the encoded terminal goal, pursued for the whole remaining budget, is
always one more candidate. The option value scores every candidate with the true
remaining budget and ranks them by the mean over its heads plus `risk` times their
spread. One latent-goal executor pursues the choice. Nothing defines what a subgoal is
or when it has been reached.

Each step the planner re-scores the current option with its remaining duration and
the cached candidates, including the goal, and switches when another beats it by more
than `margin` times the spread. It samples new candidates only when the current
option's duration is spent, its value falls by more than `margin` times the spread from
its value at selection, or the encoded observation departs from the latent path the
chosen sample predicted.

Two settings change where candidates come from and when the goal may be left:

- `snap` replaces every sampled latent with the nearest encoding in a bank of archive
  states, so candidates are states the executor was trained to reach and the value was
  trained on, rather than samples off the encoding manifold.
- `floor` makes the goal the default: the planner leaves it, at a decision or by a
  switch, only for a candidate whose advantage over the goal, valued by heads that took
  no part in choosing it, exceeds `margin` times its spread. Choosing the best of many
  noisy values otherwise favours overrated candidates, and direct pursuit of the goal
  should be the floor of the planner.

With a `follower`, the completion and the value work in the abstract latent, and the
executor no longer pursues a chosen subgoal itself: the follower makes an executor for
each subgoal when it is selected. `planning/paths.py` generates a path in the full
latent whose waypoints the latent executor pursues in turn; `planning/realization.py`
realizes the subgoal as a trajectory in the state space, which a tracker follows. The
goal is pursued by its full encoding.

With `arrival`, a subgoal also ends when the completion's outcome head judges it
reached: an abstract subgoal is a region, which the executor may pass through before
its duration is spent.

With `chain` (docs/chain-planner.md), each sampled route is one candidate: a whole
chain of subgoals, the route's points in order, ending at the goal. The candidate is
pursued toward its first point, and valued as the product of its hop probabilities,
G at time cost 0 from the current state to the first point and between consecutive
points over their offsets, so the first subgoal is valued assuming the later ones are
achieved. The goal alone competes at every decision as a one-hop chain over at most
`hop_limit` actions, valued by G over that span: G over a longer span is not trusted.
Pursued, it is decided anew when that span ends. Expected utility, with success at
the chain's end and failure costing the whole remaining budget, is
J (1 - λ b) - (1 - J) λ r for a chain of probability J and span b, with r remaining.
With `follow`, the planner keeps to the chosen chain: once the outcome head judges the
current point reached, it pursues the chain's next point not yet reached, and the goal
after the last one, or the goal at once if it is worth more as a one-hop chain; it
samples chains anew only when a hop's duration ends unreached, or on the usual value
and switch tests. An ablation, `chain_value="direct"`, values a chain after its
current point by the single long-range G instead of its later hops.

With `chain_values` (docs/chain-planner.md, "Chain values in the option planner"),
the option planner keeps its candidates, its floor and its execution, and only its
long-range estimates are replaced: a candidate at a route's point k, pursued for that
point's offset, is valued as the chain from the current state to that point and on
through the route's later points to the goal, the product of the hops' G at time cost
0, with the same expected utility as above. A first hop longer than `hop_limit` is not
a candidate, a point the current state is already in (by `skip_reached`) is not one,
and the goal competes as a hop of at most `hop_limit` actions.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from worth_reaching.data.trajectory_windows import query_offsets
from worth_reaching.models.training import stream_seed, tensor
from worth_reaching.planning.receding_goals import completion_context


@dataclass(frozen=True, slots=True)
class PlannerConfig:
    time_cost: float = 0.001
    samples: int = 8
    """Flow samples per decision; each contributes one candidate per query offset."""
    risk: float = 0.0
    """Rank by mean + risk × spread across heads: negative is cautious."""
    margin: float = 1.0
    """Switch or regenerate only on value changes beyond this many spreads."""
    subgoals: bool = True
    """Sample candidates from the world model; otherwise pursue the goal only."""
    goal_candidate: bool = True
    interrupt: bool = True
    slots: tuple[int, ...] | None = None
    """Restrict durations to these query offsets, for a fixed-duration ablation."""
    surprise: float | None = None
    """Squared latent distance from the predicted path that triggers new candidates."""
    proposal_budgets: tuple[float, ...] = (1.0,)
    """Fractions of the remaining budget the world model is conditioned on when it
    samples candidates. Shorter budgets give faster routes; the value still scores every
    candidate with the true remaining budget."""
    explore: float = 0.0
    """Probability of pursuing a random sampled candidate at a decision, for collecting
    the executor's attempts. The draw is uniform over proposal budgets, then uniform
    within the budget. The terminal goal is left out: collection tries it on every
    training reset in an episode of its own."""
    explore_first: bool = False
    """Pursue a sampled candidate drawn as `explore` draws it at the first decision,
    then plan greedily. Its value carries no selection, so comparing it with the
    realized return checks the value's calibration apart from the argmax."""
    commit_first: bool = False
    """Pursue the first decision's option for its whole commanded duration, without
    switching or new candidates, then plan as usual. The realized return is then that
    option's own return, which its value estimates."""
    floor: bool = False
    """Leave the terminal goal only for a candidate whose held-out advantage over it
    exceeds `margin` times that advantage's spread across heads."""
    snap: bool = False
    """Replace each sampled latent with the nearest encoded archive state in the
    planner's bank."""
    arrival: float | None = None
    """Decide anew once the completion's outcome head gives at least this probability
    that the current subgoal has been reached; needs a completion with that head."""
    chain: bool = False
    """Value each sampled route as a whole chain of hops (see the module notes)."""
    hop_limit: int = 200
    """Under `chain`, the longest span G is trusted over: the goal alone competes
    as a hop of at most this many actions."""
    min_hop: int = 25
    """Under `chain`, the shortest first hop: a chain is pursued toward its first
    point at least this many actions ahead, and earlier points are skipped. Short
    proposal budgets otherwise give first hops of a few actions, and the planner
    decides again every few actions."""
    events: bool = False
    """Under `chain`, routes from a completion of key changes (`models/key_changes.py`):
    a route's points are walked from the current state and a point is kept only where
    the outcome head places it outside the last kept point's region; each kept point
    is reached in the actions the completion's duration model predicts from the one
    before, and the goal in what is left of the budget. `min_hop` does not apply."""
    follow: bool = False
    """Under `chain`, keep to the chosen chain: on arrival at its current point,
    pursue its next point (see the module notes). Needs `skip_reached`, which also
    sets the arrival threshold."""
    skip_reached: float | None = 0.9
    """Under `chain`, also skip leading points whose region the current state is
    already in, by the completion's outcome head at least this probability: a
    subgoal already achieved is not one, and a chain that starts by staying put
    loses nothing by the product of its hops, so the planner otherwise defers the
    work at every decision."""
    chain_values: bool = False
    """Value the option planner's own candidates as chains of hops instead of by the
    long-range option value (see the module notes)."""
    chain_value: str = "hops"
    """Under `chain`, how a chain is valued after its current point: "hops", by the
    product of its later hops; "direct", an ablation, by G from that point straight to
    the goal over the chain's remaining span, the single long-range value."""
    dp: str | None = None
    """Value the planner's own candidates with a value trained by dynamic programming
    over subgoals (`models/chain_value.py`, docs/value-dp.md): a candidate held for
    `d` actions is worth reaching it, times `V*` from it to the goal over the rest of
    the budget. "reach_g": reaching it by the offline goal head at time cost 0;
    "reach_dp": by `V*` itself, the best chain to it."""
    dp_goal: str = "hop"
    """Under `dp`, the goal's own value: "hop", one hop over the span the completion
    gives its last hop at the remaining budget, consistent with chains; "oneshot", the
    offline goal head over the whole remaining budget (a control)."""
    route: bool = False
    """With a follower that has a route executor, a chosen subgoal is pursued along
    the whole route it was sampled on: its earlier points and the subgoal, in order and
    without times (`models/route_executor.py`). Decisions are unchanged."""

    def __post_init__(self) -> None:
        if (
            self.time_cost < 0
            or self.samples < 1
            or self.margin < 0
            or not (self.subgoals or self.goal_candidate)
            or (self.slots is not None and not self.slots)
            or (self.surprise is not None and self.surprise <= 0)
            or not self.proposal_budgets
            or not all(0 < fraction <= 1 for fraction in self.proposal_budgets)
            or not 0 <= self.explore <= 1
            or (self.floor and not (self.subgoals and self.goal_candidate))
            or (self.arrival is not None and not 0 < self.arrival < 1)
            or (self.chain and (self.floor or self.slots is not None))
            or self.hop_limit < 1
            or self.min_hop < 1
            or (self.skip_reached is not None and not 0 < self.skip_reached < 1)
            or (self.follow and not (self.chain and self.skip_reached is not None))
            or self.chain_value not in ("hops", "direct")
            or (self.chain_values and (self.chain or self.slots is not None))
            or (self.events and not self.chain)
            or self.dp not in (None, "reach_g", "reach_dp")
            or self.dp_goal not in ("hop", "oneshot")
            or (self.dp is not None and (self.chain or self.chain_values))
            or (self.route and (self.chain or self.chain_values or self.dp))
        ):
            raise ValueError(
                "Use a non-negative time cost and margin, positive samples, at "
                "least one source of candidates, and both for the floor"
            )


@dataclass(slots=True)
class Option:
    latent: np.ndarray
    duration: int
    """Actions left when the option was last (re)selected."""
    start: int
    goal: bool = False
    path: tuple[tuple[int, np.ndarray], ...] = ()
    """Predicted latents at earlier offsets, as (step, latent)."""
    source: int = -1
    """The proposal budget that produced the candidate; -1 for the terminal goal."""
    tail: np.ndarray | None = None
    """Under `chain`: the probability, per head, of the hops after the first point,
    through the later points to the goal."""
    span: int = 0
    """Under `chain`: the actions from the first point to the goal along the chain."""
    rest: np.ndarray | None = None
    """Under `chain`: the later points, in order, shape (points, latent)."""
    spans: np.ndarray | None = None
    """Under `chain`: the actions of each hop after the first point, into each later
    point and last into the goal."""
    hops: np.ndarray | None = None
    """Under `chain`: the probability of each of those hops, shape (heads, hops)."""
    pursue: Callable[..., np.ndarray] | None = None
    """With a follower: the executor made for this subgoal when it was last selected,
    called as `pursue(observation, None)` once per action."""


@dataclass(slots=True)
class Selected:
    option: Option
    value: float
    spread: float


@dataclass
class PlannerLog:
    generations: int = 0
    switches: int = 0
    triggers: dict[str, int] = field(default_factory=dict)
    """New decisions by cause: start, duration, value or surprise."""
    pursued: list[tuple[int, np.ndarray, int, bool]] = field(default_factory=list)
    """Each option the executor started pursuing, as (step, latent, duration, by_value),
    with the duration it was commanded: at most this many actions. `by_value` is whether
    the value chose it among several candidates, not exploration or a lone goal."""
    decisions: list[dict] = field(default_factory=list)
    """Each new decision: its trigger, the chosen option and the values it compared."""
    switch_log: list[dict] = field(default_factory=list)
    """Each switch among cached candidates, with the values before and after."""
    commit_end: dict | None = None
    """Under `commit_first`, where the committed option left the agent: latent
    distances from the start and from the reached state to the option's latent and to
    the goal, and V at the reached state and at the option's latent. None if the
    episode succeeded or ended first."""


class OptionPlanner:
    def __init__(
        self,
        completion,
        value,
        act_latent: Callable[[np.ndarray, np.ndarray], np.ndarray],
        key: int,
        limit: int,
        config: PlannerConfig,
        *,
        action_size: int,
        bank: np.ndarray | None = None,
        follower=None,
        chain_value=None,
    ):
        """`bank` holds encoded archive states, shape (states, latent), for `snap`.
        `follower` is a `PathFollower` when subgoals live in an abstract latent."""
        if config.snap and (bank is None or not len(bank)):
            raise ValueError("Snapping candidates needs a bank of encoded states")
        if config.arrival is not None and getattr(completion, "reach", None) is None:
            raise ValueError("Judging arrival needs a completion with an outcome head")
        if (config.chain or config.chain_values) and getattr(value, "g", None) is None:
            raise ValueError("Valuing chains needs a value with a goal head")
        if (
            (config.chain or config.chain_values)
            and config.skip_reached is not None
            and getattr(completion, "reach", None) is None
        ):
            raise ValueError("Skipping reached points needs an outcome head")
        if config.dp is not None and (
            chain_value is None or getattr(value, "g", None) is None
        ):
            raise ValueError("A DP-valued planner needs a chain value and a goal head")
        if config.events and (
            getattr(completion, "durations", None) is None
            or getattr(completion, "reach", None) is None
        ):
            raise ValueError("Key-change chains need a duration model and outcome head")
        if config.route and getattr(follower, "route", None) is None:
            raise ValueError("Following whole routes needs a route executor")
        self.completion, self.value, self.act_latent = completion, value, act_latent
        self.chain_value = chain_value
        self.bank = bank
        self.key, self.limit, self.config = key, limit, config
        self.history: deque = deque(maxlen=completion.config.history)
        self.last_action = np.zeros(action_size, dtype=np.float32)
        self.step = 0
        self.current: Selected | None = None
        self.cache: list[Option] = []
        self.ranked: np.ndarray | None = None
        """The utility of each cached candidate at the latest decision."""
        self.start_latent: np.ndarray | None = None
        self.follower = follower
        self.goal_latent: np.ndarray | None = None
        """The goal's full encoding, for the executor, with a follower."""
        self.log = PlannerLog()

    def encode(self, observation: np.ndarray) -> np.ndarray:
        completion = self.completion
        normalized = (observation - completion.mean) / completion.scale
        return completion.codec.encode(tensor(normalized)[None]).detach().numpy()[0]

    def __call__(self, observation: np.ndarray, goal: np.ndarray) -> np.ndarray:
        self.history.append((observation, self.last_action))
        remaining = self.limit - self.step
        state, target = self.encode(observation), self.encode(goal)
        trigger = self._trigger(state, target, remaining)
        if trigger is not None:
            self.log.triggers[trigger] = self.log.triggers.get(trigger, 0) + 1
            self._decide(observation, goal, state, target, remaining, trigger)
        action = np.asarray(self._act(observation, goal), dtype=np.float32)
        self.last_action = action
        self.step += 1
        return action

    def _act(self, observation: np.ndarray, goal: np.ndarray) -> np.ndarray:
        option = self.current.option
        if self.follower is None:
            return self.act_latent(observation, option.latent)
        if option.goal:
            if self.goal_latent is None:
                self.goal_latent = self.follower.encode(goal)
            return self.act_latent(observation, self.goal_latent)
        return option.pursue(observation, None)

    def _follow(self, option: Option) -> None:
        """Make the executor of a newly selected subgoal, with a follower."""
        if self.follower is None or option.goal:
            return
        if self.config.route:
            option.pursue = self.follower.route_pursuer(
                [latent for _, latent in option.path] + [option.latent],
                stream_seed(self.key, self.step, 3),
            )
            return
        option.pursue = self.follower.pursuer(
            list(self.history),
            option.latent,
            option.duration,
            stream_seed(self.key, self.step, 3),
        )

    def _left(self, option: Option, remaining: int) -> int:
        if option.goal and not (self.config.chain or self.config.chain_values):
            return remaining
        return option.duration - (self.step - option.start)

    def _trigger(self, state, target, remaining) -> str | None:
        """Why to sample new candidates, if at all, after switching among cached ones."""
        if self.current is None:
            return "start"
        option = self.current.option
        if self.config.follow and option.rest is not None:
            reached = (
                float(self.completion.arrival(state[None], option.latent, 1.0)[0])
                >= self.config.skip_reached
            )
            if reached:
                self._advance(state, target, remaining)
                return None
        if self._left(option, remaining) <= 0:
            if self._committed():
                self._log_commit_end(state, target, remaining)
            return "duration"
        config = self.config
        if (
            config.arrival is not None
            and not option.goal
            and not self._committed()
            and float(self.completion.arrival(state[None], option.latent, 1.0)[0])
            >= config.arrival
        ):
            return "arrival"
        if not config.interrupt or self._committed():
            return None
        if config.surprise is not None:
            for step, latent in option.path:
                if step == self.step:
                    if float(np.sum(np.square(state - latent))) > config.surprise:
                        return "surprise"
        options = [option] + [other for other in self.cache if other is not option]
        options = [other for other in options if self._left(other, remaining) > 0]
        heads = self._score(state, target, options, remaining)
        utility = self._utility(heads)
        spread = heads.std(axis=0)
        if utility[0] < self.current.value - config.margin * self.current.spread:
            return "value"
        best = int(np.argmax(utility))
        if (
            best
            and utility[best] - utility[0]
            > config.margin * max(spread[0], spread[best])
            and not (config.floor and option.goal and self._detour(heads, 0)[0] is None)
        ):
            chosen = options[best]
            chosen.duration, chosen.start = self._left(chosen, remaining), self.step
            self.log.switch_log.append(
                {
                    "step": self.step,
                    "remaining": remaining,
                    "duration": chosen.duration,
                    "goal": chosen.goal,
                    "source": chosen.source,
                    "value": float(utility[best]),
                    "previous_value": float(utility[0]),
                }
            )
            self.current = Selected(chosen, float(utility[best]), float(spread[best]))
            self._follow(chosen)
            self.log.switches += 1
            self.log.pursued.append((self.step, chosen.latent, chosen.duration, True))
        return None

    def _committed(self) -> bool:
        """Whether the first decision's option is still committed to."""
        return (
            self.config.commit_first
            and len(self.log.decisions) == 1
            and not self.log.switches
        )

    def _log_commit_end(self, state, target, remaining: int) -> None:
        """Did the committed option reach its latent, and what did the value expect?

        Offline, an option's latent is where the demonstrator was after its duration,
        so the value learns the option as if the executor always arrived there. V at
        the latent against V at the reached state measures what that assumption adds.
        """
        option, first = self.current.option, self.log.decisions[0]
        start = self.start_latent
        values = self.value.state_score(
            np.stack([state, option.latent]), target, remaining, self.config.time_cost
        ).mean(axis=0)
        self.log.commit_end = {
            "step": self.step,
            "duration": first["duration"],
            "goal": option.goal,
            "value": first["value"],
            "start_to_latent": float(np.linalg.norm(option.latent - start)),
            "reached_to_latent": float(np.linalg.norm(option.latent - state)),
            "start_to_goal": float(np.linalg.norm(target - start)),
            "reached_to_goal": float(np.linalg.norm(target - state)),
            "latent_to_goal": float(np.linalg.norm(target - option.latent)),
            "state_value_reached": float(values[0]),
            "state_value_latent": float(values[1]),
        }

    def _score(self, state, target, options: list[Option], remaining: int):
        if self.config.dp is not None:
            return self._dp_score(state, target, options, remaining)
        if self.config.chain or self.config.chain_values:
            return self._chain_score(state, target, options, remaining)
        heads = self.value.score(
            state,
            target,
            np.stack([option.latent for option in options]),
            np.array(
                [self._left(option, remaining) for option in options], dtype=np.float32
            ),
            remaining,
            self.config.time_cost,
        )
        goals = [i for i, option in enumerate(options) if option.goal]
        if goals and getattr(self.value, "g", None) is not None:
            # A value with a goal head ranks the terminal goal by its own outcomes.
            heads[:, goals] = self.value.goal_score(
                state, target, remaining, self.config.time_cost
            )[:, None]
        return heads

    def _advance(self, state, target, remaining: int) -> None:
        """Pursue the chosen chain's next point not yet reached, or the goal."""
        option, threshold = self.current.option, self.config.skip_reached
        rest, spans, hops = option.rest, option.spans, option.hops
        index = 0
        while index < len(rest) and (
            float(self.completion.arrival(state[None], rest[index], 1.0)[0])
            >= threshold
        ):
            index += 1
        goal = self._goal_option(target, remaining)
        if index == len(rest):
            chosen = goal
        else:
            duration = int(spans[: index + 1].sum())
            later = int(spans[index + 1 :].sum())
            if self.config.chain_value == "direct":
                tail = self._direct(rest[index][None], target, [later])[:, 0]
            else:
                tail = hops[:, index + 1 :].prod(axis=-1)
            chosen = Option(
                rest[index].astype(np.float32),
                min(duration, remaining),
                self.step,
                source=option.source,
                tail=tail,
                span=later,
                rest=rest[index + 1 :],
                spans=spans[index + 1 :],
                hops=hops[:, index + 1 :],
            )
        candidates = [chosen] if chosen is goal else [chosen, goal]
        heads = self._score(state, target, candidates, remaining)
        best = int(np.argmax(self._utility(heads)))
        chosen = candidates[best]
        self.current = Selected(
            chosen, float(self._utility(heads)[best]), float(heads[:, best].std())
        )
        self._follow(chosen)
        self.log.triggers["advance"] = self.log.triggers.get("advance", 0) + 1
        self.log.pursued.append((self.step, chosen.latent, chosen.duration, False))

    def _direct(self, latents, target, spans) -> np.ndarray:
        """G from each latent straight to the goal over its span, shape (heads, rows)."""
        return self.value.hop_score(
            latents,
            np.broadcast_to(target, latents.shape),
            np.asarray(spans, dtype=np.float32),
        )

    def _goal_option(self, target, remaining: int) -> Option:
        """The goal alone; under `chain`, as a hop of at most `hop_limit` actions."""
        duration = remaining
        if self.config.chain or self.config.chain_values:
            duration = min(remaining, self.config.hop_limit)
        return Option(target, duration, self.step, goal=True)

    def _dp_score(self, state, target, options: list[Option], remaining: int):
        """Utility of each candidate, per head, from the DP value: success probability
        minus the time cost of the whole remaining budget, as a chain's utility counts
        it (`_chain_score`), so candidates rank by probability."""
        value, chains = self.value, self.chain_value
        heads = np.zeros((chains.heads, len(options)))
        subgoals = [i for i, option in enumerate(options) if not option.goal]
        if subgoals:
            latents = np.stack([options[i].latent for i in subgoals])
            lefts = np.array(
                [max(self._left(options[i], remaining), 1) for i in subgoals],
                dtype=np.float32,
            )
            here = np.broadcast_to(state, latents.shape)
            if self.config.dp == "reach_g":
                reach = value.hop_score(here, latents, lefts)
            else:
                reach = chains.score(here, latents, lefts)
            tail = chains.score(
                latents,
                np.broadcast_to(target, latents.shape),
                np.maximum(remaining - lefts, 1),
            )
            heads[:, subgoals] = reach[np.arange(len(heads)) % len(reach)] * tail
        for i, option in enumerate(options):
            if not option.goal:
                continue
            if self.config.dp_goal == "oneshot":
                goal = value.goal_score(state, target, remaining, 0.0)
            else:
                span = np.array([min(remaining, self.completion.config.max_horizon)])
                last = query_offsets(span, self.completion.config.queries)[0, -1]
                goal = value.hop_score(
                    state[None], target[None], np.array([max(remaining - last, 1)])
                )[:, 0]
            heads[:, i] = goal[np.arange(len(heads)) % len(goal)]
        return heads - self.config.time_cost * remaining

    def _chain_score(self, state, target, options: list[Option], remaining: int):
        """Expected utility of each chain, per head, from the hop probabilities."""
        lefts = np.array([self._left(option, remaining) for option in options])
        heads = self.value.hop_score(
            np.broadcast_to(state, (len(options), state.size)),
            np.stack([option.latent for option in options]),
            lefts,
        )
        spans = lefts.astype(np.float64)
        for i, option in enumerate(options):
            if not option.goal:
                heads[:, i] *= option.tail
                spans[i] += option.span
        cost = self.config.time_cost
        return heads * (1 - cost * spans) - (1 - heads) * cost * remaining

    def _decide(self, observation, goal, state, target, remaining, trigger):
        config, options = self.config, []
        if trigger == "start":
            self.start_latent = state
        if config.subgoals:
            options = self._propose(goal, remaining, target, state)
            self.log.generations += 1
        if config.goal_candidate:
            options.append(self._goal_option(target, remaining))
        heads = self._score(state, target, options, remaining)
        utility = self._utility(heads)
        best = int(np.argmax(utility))
        detour = None
        if config.floor:
            goal_index = len(options) - 1
            chosen, *detour = self._detour(heads, goal_index)
            best = goal_index if chosen is None else chosen
        greedy = best
        sources = sorted({option.source for option in options} - {-1})
        explore = config.explore_first and trigger == "start"
        if (config.explore or explore) and sources:
            rng = np.random.default_rng(stream_seed(self.key, self.step, 2))
            if rng.random() < config.explore or explore:
                source = sources[int(rng.integers(len(sources)))]
                members = [
                    i for i, option in enumerate(options) if option.source == source
                ]
                best = members[int(rng.integers(len(members)))]
        chosen = options[best]
        self.current = Selected(
            chosen, float(utility[best]), float(heads[:, best].std())
        )
        self._follow(chosen)
        self.cache, self.ranked = options, utility
        by_value = best == greedy and len(options) > 1
        self.log.pursued.append((self.step, chosen.latent, chosen.duration, by_value))
        sampled = [i for i, option in enumerate(options) if not option.goal]
        with_goal = options[-1].goal
        self.log.decisions.append(
            {
                "step": self.step,
                "trigger": trigger,
                "remaining": remaining,
                "duration": chosen.duration,
                "goal": chosen.goal,
                "source": chosen.source,
                "explored": best != greedy,
                "value": float(utility[best]),
                "goal_value": float(utility[-1]) if with_goal else None,
                "best_sampled_value": float(utility[sampled].max())
                if sampled
                else None,
                "candidates": len(options),
                "spread": float(heads[:, best].std()),
                "goal_spread": float(heads[:, -1].std()) if with_goal else None,
                "sampled_mean": float(utility[sampled].mean()) if sampled else None,
                "sampled_median": float(np.median(utility[sampled]))
                if sampled
                else None,
                "holdout_value": self._holdout(heads),
                "detour_advantage": detour[0] if detour else None,
                "detour_spread": detour[1] if detour else None,
            }
        )

    def _utility(self, heads: np.ndarray) -> np.ndarray:
        return heads.mean(axis=0) + self.config.risk * heads.std(axis=0)

    def _detour(self, heads: np.ndarray, goal: int) -> tuple[int | None, float, float]:
        """The sampled candidate worth leaving the goal for, if any, and the mean and
        spread of its held-out advantage.

        Each head in turn values the candidate the other heads rank first, against its
        own value of the goal; held out, it carries none of the selection's bias, as
        far as the heads' errors are independent. The goal is left only if the mean
        advantage exceeds `margin` times its spread, for the candidate all heads rank
        first.
        """
        sampled = np.delete(np.arange(heads.shape[1]), goal)
        if not len(sampled):
            return None, 0.0, 0.0
        values = heads[:, sampled]
        advantage = np.array(
            [
                values[head, int(np.argmax(self._utility(np.delete(values, head, 0))))]
                - heads[head, goal]
                for head in range(len(heads))
            ]
        )
        mean, spread = float(advantage.mean()), float(advantage.std())
        if mean <= self.config.margin * spread:
            return None, mean, spread
        return int(sampled[int(np.argmax(self._utility(values)))]), mean, spread

    def _snap(self, latents: np.ndarray) -> np.ndarray:
        """The nearest encoded archive state to each latent."""
        bank = self.bank
        distances = np.sum(np.square(bank), axis=1)[None] - 2 * latents @ bank.T
        return bank[np.argmin(distances, axis=1)]

    def _holdout(self, heads: np.ndarray) -> float:
        """Each head's value of the candidate the other heads rank first, averaged.

        The greedy choice's own utility is biased upward by the noise it was selected
        for; a head that took no part in the selection is not, as far as the heads'
        errors are independent. The gap between the two estimates that bias.
        """
        held = []
        for head in range(len(heads)):
            others = np.delete(heads, head, axis=0)
            held.append(heads[head, int(np.argmax(self._utility(others)))])
        return float(np.mean(held))

    def _propose(self, goal, remaining, target, state) -> list[Option]:
        completion, options = self.completion, []
        queries = completion.config.queries
        for index, fraction in enumerate(self.config.proposal_budgets):
            budget = max(min(remaining, queries + 1), round(remaining * fraction))
            context = completion_context(
                list(self.history), goal, budget, completion.config
            )
            routes, _ = completion.propose(
                context,
                stream_seed(self.key, self.step, index),
                candidates=self.config.samples,
            )
            offsets = np.maximum(context.offsets[0], 1)
            if self.config.events:
                options += self._event_chains(routes[0], budget, target, index, state)
                continue
            if self.config.chain:
                options += self._chains(
                    routes[0], offsets, budget, target, index, state
                )
                continue
            if self.config.chain_values:
                options += self._chain_candidates(
                    routes[0], offsets, budget, target, index, state
                )
                continue
            slots = self.config.slots or range(len(offsets))
            options += [
                Option(
                    route[slot].astype(np.float32),
                    int(offsets[slot]),
                    self.step,
                    path=tuple(
                        (self.step + int(offsets[earlier]), route[earlier])
                        for earlier in range(slot)
                    ),
                    source=index,
                )
                for route in routes[0]
                for slot in slots
                if slot < len(offsets)
            ]
        if self.config.snap:
            snapped = self._snap(np.stack([option.latent for option in options]))
            for option, latent in zip(options, snapped, strict=True):
                option.latent = latent.astype(np.float32)
        return options

    def _chains(self, routes, offsets, budget, target, source, state) -> list[Option]:
        """One candidate per route: pursue its first point at least `min_hop`
        actions ahead and not yet reached, valued with the hops of the rest of the
        chain, through its later points to the goal."""
        config = self.config
        count, points, size = routes.shape
        open_ = np.broadcast_to(offsets >= config.min_hop, (count, points)).copy()
        if config.skip_reached is not None:
            reached = self.completion.arrival(routes.reshape(-1, size), state, 1.0)
            open_ &= reached.reshape(count, points) < config.skip_reached
        # The first open point, or the last point when none is.
        first = np.where(open_.any(axis=1), open_.argmax(axis=1), points - 1)
        ends = np.concatenate(
            [routes[:, 1:], np.broadcast_to(target, (count, 1, size))], axis=1
        )
        spans = np.diff(np.append(offsets, max(budget, offsets[-1] + 1)))
        hops = self.value.hop_score(
            routes.reshape(-1, size), ends.reshape(-1, size), np.tile(spans, count)
        ).reshape(-1, count, points)
        later = np.arange(points)[None] >= first[:, None]
        tails = np.where(later[None], hops, 1.0).prod(axis=-1)
        if config.chain_value == "direct":
            tails = self._direct(
                routes[np.arange(count), first],
                target,
                [spans[start:].sum() for start in first],
            )
        return [
            Option(
                route[first[i]].astype(np.float32),
                int(offsets[first[i]]),
                self.step,
                path=(),
                source=source,
                tail=tails[:, i],
                span=int(spans[first[i] :].sum()),
                rest=route[first[i] + 1 :],
                spans=spans[first[i] :],
                hops=hops[:, i, first[i] :],
            )
            for i, route in enumerate(routes)
        ]

    def _event_chains(self, routes, budget, target, source, state) -> list[Option]:
        """One candidate per route of key changes (see `events`): its first change,
        valued with the hops through its later changes to the goal. A route that
        never leaves the current region is left out; the goal covers it."""
        from worth_reaching.models.key_changes import region_radius

        completion = self.completion
        radius = region_radius(completion)
        chains = []
        for route in routes:
            kept, anchor = [], state
            for point in route:
                if np.linalg.norm(point - anchor) > radius:
                    kept.append(point)
                    anchor = point
            if kept:
                chains.append(np.stack(kept))
        if not chains:
            return []
        origins = np.concatenate([np.vstack((state[None], c[:-1])) for c in chains])
        steps = completion.hop_durations(origins, np.concatenate(chains))
        starts, ends, spans, layout, at = [], [], [], [], 0
        for chain in chains:
            offsets = np.minimum(np.cumsum(steps[at : at + len(chain)]), budget)
            at += len(chain)
            later = np.append(np.diff(offsets), max(budget - offsets[-1], 1))
            later = np.maximum(later, 1)
            starts.append(chain)
            ends.append(np.vstack((chain[1:], target[None])))
            spans.append(later)
            layout.append(offsets)
        hops = self.value.hop_score(
            np.concatenate(starts), np.concatenate(ends), np.concatenate(spans)
        )
        options, at = [], 0
        for chain, offsets, later in zip(chains, layout, spans, strict=True):
            chain_hops = hops[:, at : at + len(chain)]
            at += len(chain)
            options.append(
                Option(
                    chain[0].astype(np.float32),
                    int(max(offsets[0], 1)),
                    self.step,
                    path=(),
                    source=source,
                    tail=chain_hops.prod(axis=-1),
                    span=int(later.sum()),
                    rest=chain[1:],
                    spans=later,
                    hops=chain_hops,
                )
            )
        return options

    def _chain_candidates(
        self, routes, offsets, budget, target, source, state
    ) -> list[Option]:
        """The option planner's candidates, every point of every route pursued for its
        offset, each valued as the chain through the route's later points to the goal.
        Points beyond `hop_limit` actions, or whose region the current state is
        already in, are left out."""
        config = self.config
        count, points, size = routes.shape
        open_ = np.broadcast_to(offsets <= config.hop_limit, (count, points)).copy()
        if config.skip_reached is not None:
            reached = self.completion.arrival(routes.reshape(-1, size), state, 1.0)
            open_ &= reached.reshape(count, points) < config.skip_reached
        ends = np.concatenate(
            [routes[:, 1:], np.broadcast_to(target, (count, 1, size))], axis=1
        )
        spans = np.diff(np.append(offsets, max(budget, offsets[-1] + 1)))
        hops = self.value.hop_score(
            routes.reshape(-1, size), ends.reshape(-1, size), np.tile(spans, count)
        ).reshape(-1, count, points)
        # The product of each route's hops from each point on, per head.
        tails = np.flip(np.cumprod(np.flip(hops, axis=-1), axis=-1), axis=-1)
        return [
            Option(
                route[slot].astype(np.float32),
                int(offsets[slot]),
                self.step,
                path=tuple(
                    (self.step + int(offsets[earlier]), route[earlier])
                    for earlier in range(slot)
                ),
                source=source,
                tail=tails[:, i, slot],
                span=int(spans[slot:].sum()),
            )
            for i, route in enumerate(routes)
            for slot in range(points)
            if open_[i, slot]
        ]


def surprise_threshold(completion, batch, seed: int, quantile: float) -> float:
    """A quantile of the squared distance from sampled routes to encoded futures."""
    routes, _ = completion.propose(batch.context, seed, candidates=1)
    normalized = (batch.targets - completion.mean) / completion.scale
    truth = completion.codec.encode(tensor(normalized)).detach().numpy()
    distances = np.sum(np.square(routes[:, 0] - truth), axis=-1)
    return float(np.quantile(distances, quantile))
