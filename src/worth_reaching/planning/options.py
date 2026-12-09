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
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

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
    ):
        """`bank` holds encoded archive states, shape (states, latent), for `snap`.
        `follower` is a `PathFollower` when subgoals live in an abstract latent."""
        if config.snap and (bank is None or not len(bank)):
            raise ValueError("Snapping candidates needs a bank of encoded states")
        if config.arrival is not None and getattr(completion, "reach", None) is None:
            raise ValueError("Judging arrival needs a completion with an outcome head")
        self.completion, self.value, self.act_latent = completion, value, act_latent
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
        option.pursue = self.follower.pursuer(
            list(self.history),
            option.latent,
            option.duration,
            stream_seed(self.key, self.step, 3),
        )

    def _left(self, option: Option, remaining: int) -> int:
        if option.goal:
            return remaining
        return option.duration - (self.step - option.start)

    def _trigger(self, state, target, remaining) -> str | None:
        """Why to sample new candidates, if at all, after switching among cached ones."""
        if self.current is None:
            return "start"
        option = self.current.option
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

    def _decide(self, observation, goal, state, target, remaining, trigger):
        config, options = self.config, []
        if trigger == "start":
            self.start_latent = state
        if config.subgoals:
            options = self._propose(goal, remaining)
            self.log.generations += 1
        if config.goal_candidate:
            options.append(Option(target, remaining, self.step, goal=True))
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
                "goal_value": float(utility[-1]) if config.goal_candidate else None,
                "best_sampled_value": float(utility[sampled].max())
                if sampled
                else None,
                "candidates": len(options),
                "spread": float(heads[:, best].std()),
                "goal_spread": float(heads[:, -1].std())
                if config.goal_candidate
                else None,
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

    def _propose(self, goal, remaining) -> list[Option]:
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


def surprise_threshold(completion, batch, seed: int, quantile: float) -> float:
    """A quantile of the squared distance from sampled routes to encoded futures."""
    routes, _ = completion.propose(batch.context, seed, candidates=1)
    normalized = (batch.targets - completion.mean) / completion.scale
    truth = completion.codec.encode(tensor(normalized)).detach().numpy()
    distances = np.sum(np.square(routes[:, 0] - truth), axis=-1)
    return float(np.quantile(distances, quantile))
