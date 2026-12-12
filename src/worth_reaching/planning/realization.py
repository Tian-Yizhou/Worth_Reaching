"""Follow a generated state trajectory into a subgoal region.

The realization model turns the chosen region and its duration into keyframes in the
real state space; the tracker moves toward the next keyframe not yet due. Every
`replan` steps the trajectory is generated again from the current state with the
steps left, so a drift from the keyframes does not accumulate.

`RealizationPursuit` is the planner's follower: it realizes each chosen subgoal this
way, and the terminal goal is pursued by the original executor from its full encoding,
so direct pursuit stays the planner's floor.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from worth_reaching.models.realization import Realization, Tracker
from worth_reaching.models.training import stream_seed


class RealizationFollower:
    def __init__(
        self, realization: Realization, tracker: Tracker, *, replan: int | None = 16
    ):
        if replan is not None and replan < 1:
            raise ValueError("Replan after at least one step, or never (None)")
        self.realization, self.tracker, self.replan = realization, tracker, replan
        self.region = self.keyframes = self.offsets = None
        self.left = self.since = self.seed = self.generations = 0

    def start(self, state: np.ndarray, region: np.ndarray, span: int, seed: int):
        """Pursue `region` for `span` steps from `state`."""
        self.region, self.left, self.seed, self.generations = region, int(span), seed, 0
        self._generate(state)

    def _generate(self, state: np.ndarray) -> None:
        sampled, self.offsets = self.realization.sample(
            state,
            self.region,
            max(self.left, 1),
            stream_seed(self.seed, self.generations),
        )
        self.keyframes, self.since = sampled[0], 0
        self.generations += 1

    def target(self) -> tuple[np.ndarray, int]:
        """The next keyframe not yet due and the steps until it is."""
        due = np.flatnonzero(self.offsets > self.since)
        index = int(due[0]) if len(due) else len(self.offsets) - 1
        return self.keyframes[index], max(int(self.offsets[index]) - self.since, 1)

    def act(self, state: np.ndarray) -> np.ndarray:
        if self.replan is not None and self.since >= self.replan and self.left > 0:
            self._generate(state)
        keyframe, gap = self.target()
        action = self.tracker.act(state, keyframe, gap)
        self.since += 1
        self.left -= 1
        return action


@dataclass(frozen=True, slots=True)
class RealizationPursuit:
    """Pursue abstract subgoals by realizing them in the state space.

    Has the interface of `planning.paths.PathFollower`: `encode` gives the goal's full
    encoding for the original executor, and `pursuer` an executor for one subgoal."""

    realization: Realization
    tracker: Tracker
    encode_goal: Callable[[np.ndarray], np.ndarray]
    """The full world model's encoding of one observation."""
    replan: int | None = 16

    def encode(self, observation: np.ndarray) -> np.ndarray:
        return self.encode_goal(np.asarray(observation))

    def pursuer(
        self,
        history: Sequence[tuple[np.ndarray, np.ndarray]],
        subgoal: np.ndarray,
        duration: int,
        seed: int,
    ) -> Callable[..., np.ndarray]:
        """An executor for one subgoal from the latest observation of `history`:
        `act(observation, _)` follows a trajectory realized for `duration` steps."""
        follower = RealizationFollower(
            self.realization, self.tracker, replan=self.replan
        )
        follower.start(history[-1][0], subgoal, max(int(duration), 1), seed)

        def act(observation: np.ndarray, _latent=None) -> np.ndarray:
            return follower.act(observation)

        return act
