"""Plan over chains of key changes (`models/key_chain.py`).

At a decision the chain completion samples chains of key changes from the current state
to the goal, given the history (the states where earlier decisions were made). Each
chain is cut where it reaches the goal (the `Same` network: the success test can no
longer tell the point from the goal) and where it repeats a point. Only proposed
chains are candidates: going straight to the goal (the empty chain) is one only when a
proposal cuts down to it, when the completion puts no key change between the state and
the goal. The chain value scores every chain as a whole: the probability of reaching
the goal within the remaining budget along it. The best chain is followed by the route
executor, in order and without times.

The history is the states where decisions were made, the current one included, as in
training the key changes passed so far include the one the current state began with.
A new decision is made when the chain's first point is reached (the state is the same
as it, for success), or when the state
comes to rest somewhere that is neither where the last decision was made nor the next
point (`Same.resting`: how long states last, learned from demonstrations). No time
limit is set on a point.
"""

from dataclasses import dataclass, field

import numpy as np

from worth_reaching.models.key_chain import CHAIN, KeyChainModels
from worth_reaching.models.training import stream_seed
from worth_reaching.planning.realization import RouteFollower
from worth_reaching.planning.route import Route


@dataclass
class ChainLog:
    decisions: list[dict] = field(default_factory=list)
    triggers: dict[str, int] = field(default_factory=dict)


class KeyChainPlanner:
    def __init__(
        self,
        models: KeyChainModels,
        encode,
        same,
        route,
        tracker,
        key: int,
        limit: int,
        *,
        initial_points: tuple[np.ndarray, ...] | None = None,
        samples: int = 32,
        replan: int | None = 16,
    ):
        """`encode` maps one observation to its abstract latent; `same` is the `Same`
        network with its learned durations; `route` and `tracker` follow a chain.
        Supply initial_points only to override the first instruction. An empty
        tuple pursues the goal until the regular planner triggers again."""
        self.models, self.encode, self.same = models, encode, same
        self.route, self.tracker = route, tracker
        self.key, self.limit, self.samples, self.replan = key, limit, samples, replan
        self.initial_points = initial_points
        self.step = 0
        self.history: list[np.ndarray] = []
        self.chain: list[np.ndarray] = []
        self.anchor = self.goal = None
        self.run_anchor, self.run_start, self.run_judged = None, 0, False
        self.follower = None
        self.log = ChainLog()

    def _alike(self, a: np.ndarray, b: np.ndarray) -> bool:
        return bool(self.same(a[None], b[None])[0] >= 0.5)

    def _cut(self, chain: np.ndarray, state: np.ndarray) -> Route[np.ndarray]:
        """The chain's points up to the first that is the goal, without points the
        state or the previous point already is."""
        kept: list[np.ndarray] = []
        alike_goal = self.same(np.broadcast_to(self.goal, chain.shape), chain) >= 0.5
        for point, at_goal in zip(chain, alike_goal):
            if at_goal:
                break
            previous = kept[-1] if kept else state
            if not self._alike(previous, point):
                kept.append(point)
        return Route(self.goal, tuple(kept))

    def _decide(self, state: np.ndarray, trigger: str) -> None:
        self.log.triggers[trigger] = self.log.triggers.get(trigger, 0) + 1
        if trigger == "start" and self.initial_points is not None:
            selected = Route(self.goal, self.initial_points)
            self.log.decisions.append(
                dict(
                    step=0,
                    trigger=trigger,
                    supplied=True,
                    points=len(self.initial_points),
                    direct=not self.initial_points,
                )
            )
        else:
            selected = self._select(state, trigger)
        self.chain = list(selected.targets)
        self.anchor = state
        self.follower = RouteFollower(
            self.route,
            self.tracker,
            self.chain[:CHAIN],
            stream_seed(self.key, self.step, 2),
            replan=self.replan,
        )

    def _select(self, state: np.ndarray, trigger: str) -> Route[np.ndarray]:
        sampled = self.models.propose(
            self.history,
            state,
            self.goal,
            self.samples,
            stream_seed(self.key, self.step, 1),
        )
        chains = [self._cut(chain, state) for chain in sampled]
        candidates = [list(chain.intermediates) for chain in chains]
        remaining = (self.limit - self.step) / self.limit
        values = self.models.score(
            self.history, state, self.goal, candidates, remaining
        )
        best = int(np.argmax(values))
        self.log.decisions.append(
            {
                "step": self.step,
                "trigger": trigger,
                "value": float(values[best]),
                "direct": len(candidates[best]) == 0,
                "direct_proposed": float(np.mean([len(c) == 0 for c in candidates])),
                "points": len(candidates[best]),
                "mean_points": float(np.mean([len(c) for c in candidates])),
            }
        )
        return chains[best]

    def propose_first(
        self, observation: np.ndarray, goal: np.ndarray
    ) -> Route[np.ndarray]:
        """Freeze the original first decision without stepping the executor."""
        if self.history or self.step or self.initial_points is not None:
            raise ValueError("expected a fresh planner without supplied instructions")
        self.goal = self.encode(goal)
        state = self.encode(observation)
        self.history.append(state)
        return self._select(state, "start")

    def _trigger(self, state: np.ndarray) -> str | None:
        if self.anchor is None:
            return "start"
        if len(self.chain) > 1 and self._alike(self.chain[0], state):
            return "reached"
        if self.run_anchor is None or not self._alike(self.run_anchor, state):
            self.run_anchor, self.run_start, self.run_judged = state, self.step, False
            return None
        if not self.run_judged and self.same.resting(
            max(self.step - self.run_start, 1)
        ):
            self.run_judged = True
            if not self._alike(self.anchor, state) and not self._alike(
                self.chain[0], state
            ):
                return "rested"
        return None

    def __call__(self, observation: np.ndarray, goal: np.ndarray) -> np.ndarray:
        state = self.encode(observation)
        if self.goal is None:
            self.goal = self.encode(goal)
        trigger = self._trigger(state)
        if trigger is not None:
            self.history.append(state)
            self._decide(state, trigger)
        action = self.follower(observation)
        self.step += 1
        return np.asarray(action, dtype=np.float32)
