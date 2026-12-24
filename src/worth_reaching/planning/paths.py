"""Follow a generated path to an abstract subgoal.

With two representations, the planner chooses subgoals in the abstract latent, which
keeps only what decides success, and the executor pursues latents of the full encoder,
which keeps everything it needs to act. A path model, the full world model reading its
goal through the abstract encoder, turns a chosen subgoal and its duration into a
sampled latent path from the current history; the executor pursues each waypoint until
the next one is due, and the last one until the duration is spent. The terminal goal is
pursued as before, by its full encoding, so direct pursuit stays the planner's floor.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from worth_reaching.models.continuous_completion import LearnedCompletion
from worth_reaching.planning.receding_goals import completion_context

Act = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""The executor: an action toward a latent of the full encoder."""


@dataclass(frozen=True, slots=True)
class PathFollower:
    model: LearnedCompletion
    """The path model: a full world model with the abstract encoder as `goal_codec`."""
    act: Act

    def __post_init__(self) -> None:
        if self.model.goal_codec is None:
            raise ValueError("The path model must read its goal through an encoder")

    def encode(self, observation: np.ndarray) -> np.ndarray:
        """The full encoding the executor pursues, for the terminal goal."""
        return self.model.encode_observations(np.asarray(observation)[None])[0]

    def waypoints(
        self,
        history: Sequence[tuple[np.ndarray, np.ndarray]],
        subgoal: np.ndarray,
        duration: int,
        seed: int,
    ) -> tuple[tuple[int, np.ndarray], ...]:
        """(actions from now, full latent) along one sampled path to `subgoal`."""
        config = self.model.config
        duration = max(int(duration), 1)
        # The model needs a span longer than its query count; a shorter duration is
        # planned over that span and its offsets scaled back.
        budget = max(duration, config.queries + 1)
        context = completion_context(list(history), history[-1][0], budget, config)
        path = self.model.route(context, subgoal, seed)[0]
        offsets = context.offsets[0].astype(np.int64)
        if duration < budget:
            offsets = offsets * duration // budget
        offsets = np.maximum(offsets, 1)
        return tuple(
            (int(offset), latent.astype(np.float32))
            for offset, latent in zip(offsets, path, strict=True)
        )

    def pursuer(
        self,
        history: Sequence[tuple[np.ndarray, np.ndarray]],
        subgoal: np.ndarray,
        duration: int,
        seed: int,
    ) -> Act:
        """An executor for one option: `act(observation, _)` pursues the waypoints in
        turn, counting its own calls."""
        points = self.waypoints(history, subgoal, duration, seed)
        count = [0]

        def act(observation: np.ndarray, _latent=None) -> np.ndarray:
            latent = waypoint(points, count[0])
            count[0] += 1
            return self.act(observation, latent)

        return act


def waypoint(points: tuple[tuple[int, np.ndarray], ...], elapsed: int) -> np.ndarray:
    """The first waypoint not yet due after `elapsed` actions, else the last."""
    for offset, latent in points:
        if elapsed < offset:
            return latent
    return points[-1][1]
