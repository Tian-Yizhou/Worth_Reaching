"""BabyAI levels with flat public observations and OGBench-style goal observations.

The public observation is the egocentric 7×7×3 view code and the heading (148 values,
tokenized by `tasks/babyai/tokens.py`); actions are the 7 MiniGrid actions. Success is
the level's own instruction check: the episode terminates with a positive reward.

As in OGBench, a reset comes with a goal observation. The evaluator runs the BabyAI
bot from the same reset until the mission succeeds and returns the observation at
that moment; the planner sees only that observation, never the bot's route. The
mission text is not given to the planner.
"""

from copy import deepcopy
from dataclasses import dataclass

import gymnasium as gym
import minigrid  # noqa: F401 - registers MiniGrid and BabyAI environments
import numpy as np
from minigrid.utils.baby_ai_bot import BabyAIBot
from numpy.typing import NDArray

from worth_reaching.tasks.babyai.tokens import OBSERVATION_SIZE, VIEW

ACTIONS = 7
LEVELS = {
    "keycorridor": "BabyAI-KeyCorridorS3R3-v0",
    "unlockpickup": "BabyAI-BlockedUnlockPickup-v0",
    "keycorridor-large": "BabyAI-KeyCorridorS6R3-v0",
}
"""Pickup levels: the mission is complete exactly when the agent carries the object,
which the goal observation shows, so the archive-side success test is the mission."""
AGENT_CELL = slice(((VIEW // 2) * VIEW + VIEW - 1) * 3, ((VIEW // 2) * VIEW + VIEW) * 3)
EMPTY = 1
SEED_BASE = {"train": 1, "dev": 43001, "test": 83001}


def flatten(observation: dict) -> NDArray[np.float32]:
    flat = np.empty(OBSERVATION_SIZE, np.float32)
    flat[:-1] = observation["image"].reshape(-1)
    flat[-1] = observation["direction"]
    return flat


@dataclass(frozen=True, slots=True)
class BabyAIStep:
    observation: NDArray[np.float32]
    terminated: bool
    truncated: bool
    success: bool


class BabyAI:
    """One BabyAI level with flat observations and its own action limit."""

    def __init__(self, level: str) -> None:
        self.level = LEVELS.get(level, level)
        self.environment = gym.make(self.level)
        self.action_limit = self.environment.unwrapped.max_steps

    @property
    def native(self):
        return self.environment.unwrapped

    def reset(self, seed: int) -> NDArray[np.float32]:
        observation, _ = self.environment.reset(seed=seed)
        return flatten(observation)

    def step(self, action: int) -> BabyAIStep:
        if not 0 <= action < ACTIONS:
            raise ValueError(f"BabyAI actions are 0 to {ACTIONS - 1}, got {action}")
        observation, reward, terminated, truncated, _ = self.environment.step(action)
        return BabyAIStep(
            flatten(observation),
            bool(terminated),
            bool(truncated),
            bool(terminated and reward > 0),
        )

    def goal(self, seed: int) -> tuple[NDArray[np.float32], int]:
        """Evaluator side: the bot's observation when it completes the mission from
        this reset, and its number of actions."""
        self.reset(seed)
        bot = BabyAIBot(self.native)
        for index in range(self.action_limit):
            step = self.step(int(bot.replan()))
            if step.success:
                return step.observation, index + 1
            if step.terminated or step.truncated:
                break
        raise RuntimeError(f"The bot did not solve {self.level} from reset {seed}")

    def close(self) -> None:
        self.environment.close()


def reached(observations: NDArray, goals: NDArray) -> NDArray[np.bool_]:
    """Success test between observations and goal observations: the agent carries
    the object (type and color) that it carries in the goal observation."""
    carried = goals[..., AGENT_CELL]
    return (carried[..., 0] > EMPTY) & np.all(
        observations[..., AGENT_CELL][..., :2] == carried[..., :2], axis=-1
    )


@dataclass(frozen=True, slots=True)
class GoalStep:
    observation: NDArray[np.float32]
    success: bool
    done: bool


class GoalTask:
    """Evaluator-side episodes: reset with a goal observation, one-hot actions."""

    def __init__(self, level: str) -> None:
        self.env = BabyAI(level)
        self.action_limit = self.env.action_limit

    def reset(self, seed: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        goal, _ = self.env.goal(seed)
        return self.env.reset(seed), goal

    def snapshot(self):
        """Training-time branching: a copy of the whole episode state."""
        return deepcopy(self.env)

    def restore(self, snapshot) -> None:
        self.env = deepcopy(snapshot)

    def step(self, action: NDArray) -> GoalStep:
        step = self.env.step(int(np.argmax(action)))
        return GoalStep(
            step.observation, step.success, step.terminated or step.truncated
        )
