"""Craftax-Classic symbolic observations and iron-pickaxe terminal tasks."""

from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax
import numpy as np
from craftax.craftax_classic.constants import Achievement, Action, BlockType
from craftax.craftax_classic.envs.craftax_state import EnvState
from craftax.craftax_classic.envs.craftax_symbolic_env import (
    CraftaxClassicSymbolicEnvNoAutoReset,
)
from numpy.typing import NDArray

from worth_reaching.tasks.craftax.tokens import MAP

TASK = "make_iron_pickaxe"
SURVIVAL_TASK = "make_iron_pickaxe_and_survive"
RULES_VERSION = 1
TASK_RULES = {TASK: RULES_VERSION, SURVIVAL_TASK: 2}
OBSERVATION_SCHEMA = "craftax-classic-symbolic-v1"
ACTION_NAMES = {action.value: action.name.lower() for action in Action}
IRON_PICKAXE = Achievement.MAKE_IRON_PICKAXE.value
Outcome = Literal["success", "death", "timeout"]


@dataclass(frozen=True, slots=True)
class CraftaxStep:
    observation: NDArray[np.float32]
    remaining_actions: int
    outcome: Outcome | None
    crafted_iron_pickaxe: bool = False


class CraftaxClassic:
    """Own the native environments and compiled functions for one action budget."""

    def __init__(self, budget: int, task: str = TASK):
        if not 0 < budget < 2**31 - 1:
            raise ValueError("Craftax budget must be between 1 and 2147483646")
        if task not in TASK_RULES:
            raise ValueError(f"Unknown Craftax task: {task}")
        self.budget = budget
        self.task = task
        self.rules_version = TASK_RULES[task]
        native = CraftaxClassicSymbolicEnvNoAutoReset()
        params = native.default_params.replace(max_timesteps=budget)
        self.environment_id = native.name
        self._reset = jax.jit(lambda key: native.reset_env(key, params))
        self._observe = jax.jit(native.get_obs)

        @jax.jit
        def advance(key: jax.Array, state: EnvState, action: int):
            observation, next_state, _, _, _ = native.step_env(
                key, state, action, params
            )
            achievement = (
                next_state.achievements[IRON_PICKAXE]
                & ~state.achievements[IRON_PICKAXE]
            )
            tile = next_state.map[tuple(next_state.player_position)]
            death = (next_state.player_health <= 0) | (tile == BlockType.LAVA.value)
            return observation, next_state, achievement, death

        self._advance = advance

    def reset(self, key: jax.Array) -> "CraftaxEpisode":
        observation, state = self._reset(key)
        return CraftaxEpisode(self, state, np.asarray(observation))

    def restore(self, snapshot: EnvState) -> "CraftaxEpisode":
        """Create a fresh evaluation branch from a live simulator snapshot."""
        return CraftaxEpisode(self, snapshot, np.asarray(self._observe(snapshot)))


class CraftaxEpisode:
    def __init__(
        self, env: CraftaxClassic, state: EnvState, observation: NDArray[np.float32]
    ):
        self._env = env
        self._state = state
        self._remaining = env.budget - int(state.timestep)
        self._finished = False
        self.observation = observation

    def snapshot(self) -> EnvState:
        """Retain the immutable native state on the evaluation side."""
        if self._finished:
            raise RuntimeError("Cannot branch from a finished episode")
        return self._state

    def step(self, action: int, *, key: jax.Array) -> CraftaxStep:
        if self._finished:
            raise RuntimeError("Cannot step a finished episode")
        if action not in ACTION_NAMES:
            raise ValueError(f"Invalid Craftax action: {action}")
        observation, self._state, crafted, death = self._env._advance(
            key, self._state, action
        )
        crafted = bool(crafted)
        self.observation = np.asarray(observation)
        self._remaining -= 1
        outcome: Outcome | None = None
        if self._env.task == TASK and crafted:
            outcome = "success"
        elif death:
            outcome = "death"
        elif self._remaining == 0:
            achieved = self._state.achievements[IRON_PICKAXE]
            outcome = (
                "success" if self._env.task == SURVIVAL_TASK and achieved else "timeout"
            )
        self._finished = outcome is not None
        return CraftaxStep(self.observation, self._remaining, outcome, crafted)


ACTIONS = len(ACTION_NAMES)
SEED_BASE = {"train": 1, "dev": 43001, "test": 83001}
IRON_PICKAXE_ITEM = MAP + 8
"""Flat index of the iron pickaxe count (divided by 10) in the symbolic observation."""


def world_keys(seed: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Reset, transition and policy streams of one world seed."""
    root = jax.random.key(seed)
    return tuple(jax.random.fold_in(root, index) for index in range(3))


def reached(observations: NDArray, goals: NDArray) -> NDArray[np.bool_]:
    """Success test between observations and goal observations: the player holds
    an iron pickaxe when the goal observation holds one."""
    return (goals[..., IRON_PICKAXE_ITEM] > 0) & (
        observations[..., IRON_PICKAXE_ITEM] > 0
    )


def goal_observation(
    env: CraftaxClassic, expert, seed: int, attempts: int = 8
) -> tuple[NDArray[np.float32], int]:
    """Evaluator side, as in OGBench: the expert's observation when it first crafts
    an iron pickaxe from this reset, and its number of actions. Retries draw new
    transition and policy streams from the same world."""
    reset, transitions, policy = world_keys(seed)
    for attempt in range(attempts):
        episode = env.reset(reset)
        act = expert.start(int(jax.random.randint(policy, (), 0, 2**31 - 1)) + attempt)
        stream = jax.random.fold_in(transitions, attempt)
        for index in range(env.budget):
            step = episode.step(
                act(episode.observation), key=jax.random.fold_in(stream, index)
            )
            if step.crafted_iron_pickaxe:
                return step.observation, index + 1
            if step.outcome is not None:
                break
    raise RuntimeError(f"The expert did not craft an iron pickaxe in world {seed}")


@dataclass(frozen=True, slots=True)
class GoalStep:
    observation: NDArray[np.float32]
    success: bool
    done: bool


class GoalTask:
    """Evaluator-side episodes of crafting an iron pickaxe within the action limit,
    reset with the expert's goal observation; one-hot actions."""

    GOAL_SEARCH_BUDGET = 1000

    def __init__(self, action_limit: int) -> None:
        from worth_reaching.tasks.craftax.expert import CraftaxExpert

        self.action_limit = action_limit
        self.env = CraftaxClassic(action_limit, TASK)
        self.search = CraftaxClassic(self.GOAL_SEARCH_BUDGET, TASK)
        self.expert = CraftaxExpert(Path("results/checkpoints/craftax-classic-ppo-rnn"))
        self.episode = None

    def reset(self, seed: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        goal, _ = goal_observation(self.search, self.expert, seed, attempts=16)
        reset, transitions, _ = world_keys(seed)
        self.episode, self.transitions, self.index = (
            self.env.reset(reset),
            transitions,
            0,
        )
        return np.asarray(self.episode.observation, np.float32), goal

    def snapshot(self):
        """Training-time branching: the immutable native state and the step index,
        which fixes the transition stream from there."""
        return copy(self.episode), self.index

    def restore(self, snapshot) -> None:
        episode, self.index = snapshot
        self.episode = copy(episode)

    def step(self, action: NDArray) -> GoalStep:
        step = self.episode.step(
            int(np.argmax(action)), key=jax.random.fold_in(self.transitions, self.index)
        )
        self.index += 1
        return GoalStep(
            np.asarray(step.observation, np.float32),
            step.outcome == "success",
            step.outcome is not None,
        )
