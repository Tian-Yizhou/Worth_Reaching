"""The interface between a task and the method.

The method sees a task only through a `TaskAdapter`. An adapter wraps the task's own
code without changing it and prepares what the method needs: the demonstrations, the
task's success test, the sizes and action limit, and evaluation episodes. Adding an
environment means writing one adapter; the method's code stays the same.

The success test is part of the task's definition: any task states when it is solved.
The method trains on it (outcome supervision, executor values, the `Same` network's
labels) and evaluation scores with it.
"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from worth_reaching.data.trajectory_windows import ContinuousTrajectories


class Episodes(Protocol):
    """Evaluation episodes of a task. Simulator state stays inside."""

    def reset(self, task: int, seed: int) -> tuple[NDArray, NDArray]:
        """The start observation and the goal observation of a seeded reset."""

    def step(self, action: NDArray) -> tuple[NDArray, bool, bool]:
        """The next observation, whether the goal is reached, and whether the episode
        ends."""

    def close(self) -> None: ...


class TaskAdapter(Protocol):
    name: str
    environment: str
    """The environment's identifier, recorded in run manifests."""
    observation_size: int
    action_size: int
    action_limit: int
    """The task's action budget per episode."""
    tasks: tuple[int, ...]
    """The task's evaluation goals."""

    def success(self, observations: NDArray, goals: NDArray) -> NDArray[np.bool_]:
        """Whether each observation passes the task's success test with the goal at
        the same index; leading axes broadcast."""

    def demonstrations(self, split: str) -> ContinuousTrajectories:
        """Demonstrations of a split ("train" or "val"): observations, actions and the
        last row of each episode."""

    def first_seed(self, split: str) -> int:
        """The first reset seed of a split: "dev" and "test" for evaluation, "train"
        for resets played while training."""

    def starts(self, split: str, repeats: int) -> list[tuple[int, int]]:
        """Evaluation starts of a split ("dev" or "test") as (task, seed)."""

    def episodes(self) -> Episodes:
        """A fresh environment for evaluation episodes."""
