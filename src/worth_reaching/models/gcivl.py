"""Goal-conditioned implicit V-learning (GCIVL), following OGBench.

A goal-conditioned value V(s, g) is learned by expectile regression toward
r + γ V̄(s', g) with r = 0 at the goal and −1 elsewhere, using two value heads and a
Polyak-averaged target. The policy is extracted by advantage-weighted regression with
the advantage V(s', g) − V(s, g). With a constant standard deviation, the actor's
log-likelihood loss is a weighted squared error on the mean action.

The goal can be a state or, for a latent-conditioned executor, a feature row aligned
with the archive, such as the frozen encoding of every observation. Goals are fed to
the networks as they are, or, with `normalize_goals`, standardized per dimension by
the statistics of the training goals, so the executor's settings do not depend on the
scale of a particular encoder.

The value goal counts as reached either when the state is that very archive row
(`success = "row"`, as in OGBench) or when the task's own success test holds between
the state and the goal's observation (`success = "task"`). With a latent goal that
stands for every state the success test cannot tell apart, the task test asks the
executor for what the goal means rather than for one exact state.

For tokenized tasks, `goal_slots` pools a slot-structured latent goal into one vector
by attention before each network, and `tokenizer` encodes observations with a small
Transformer pooled to one vector. With `discrete` actions the actor outputs logits and
advantage-weighted regression becomes weighted cross-entropy.
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from worth_reaching.data.ogbench import StateArchive
from worth_reaching.models.training import tensor, train_stage

SUCCESS_TESTS = ("row", "task")
Reached = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True, slots=True)
class GCIVLConfig:
    updates: int = 1_000_000
    batch_size: int = 1024
    width: int = 512
    depth: int = 3
    learning_rate: float = 3e-4
    discount: float = 0.99
    expectile: float = 0.9
    alpha: float = 10.0
    tau: float = 0.005
    value_p_current: float = 0.2
    value_p_trajectory: float = 0.5
    value_p_random: float = 0.3
    normalize_goals: bool = False
    success: str = "row"
    discrete: bool = False
    """Categorical actions, given one-hot in the archive."""
    goal_slots: int = 0
    """Pool latent goals of this many slots by attention; 0 feeds them flat."""
    tokenizer: str = ""
    """Encode observations with a Transformer over these tokens; empty feeds them flat."""
    token_width: int = 64
    token_depth: int = 1

    def __post_init__(self) -> None:
        if self.success not in SUCCESS_TESTS:
            raise ValueError(f"Use a success test in {SUCCESS_TESTS}")
        probabilities = (
            self.value_p_current,
            self.value_p_trajectory,
            self.value_p_random,
        )
        if (
            min(self.updates, self.batch_size, self.width, self.depth) < 1
            or not 0 < self.discount < 1
            or not 0 < self.expectile < 1
            or not 0 < self.tau <= 1
            or self.alpha <= 0
            or min(probabilities) < 0
            or not np.isclose(sum(probabilities), 1)
        ):
            raise ValueError(
                "Use positive sizes, rates in (0, 1) and goal probabilities summing to one"
            )


def layer_norm_mlp(
    input_size: int, width: int, output_size: int, depth: int
) -> nn.Sequential:
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(input_size, width), nn.GELU(), nn.LayerNorm(width)]
        input_size = width
    layers.append(nn.Linear(input_size, output_size))
    return nn.Sequential(*layers)


def _flat_keys(state_dict, prefix, *_) -> None:
    for key in [k for k in state_dict if k.startswith(prefix)]:
        rest = key[len(prefix) :]
        if rest.split(".")[0].isdigit():
            state_dict[f"{prefix}mlp.{rest}"] = state_dict.pop(key)


def accept_flat_keys(module: nn.Module) -> None:
    """Load weights saved when the module was a bare MLP (keys `0.weight`, ...) into
    its `mlp` attribute, so runs saved before pooling existed still restore. The hook
    is a module-level function, so the module still pickles to worker processes."""
    module._register_load_state_dict_pre_hook(_flat_keys)


class Network(nn.Module):
    """An MLP on the observation and goal, each optionally pooled from tokens or
    slots first."""

    def __init__(
        self,
        observation_size: int,
        goal_size: int,
        output_size: int,
        config: GCIVLConfig,
    ):
        super().__init__()
        from worth_reaching.models.transformer import (
            SlotPool,
            TokenEncoder,
            TransformerConfig,
        )

        self.observation = self.goal = None
        if config.tokenizer:
            self.observation = TokenEncoder(
                config.tokenizer,
                config.token_width,
                TransformerConfig(
                    width=config.token_width, depth=config.token_depth, slots=1
                ),
            )
            observation_size = config.token_width
        if config.goal_slots:
            self.goal = SlotPool(goal_size, config.goal_slots, config.token_width)
            goal_size = config.token_width
        self.mlp = layer_norm_mlp(
            observation_size + goal_size, config.width, output_size, config.depth
        )
        accept_flat_keys(self)

    def forward(self, observation: Tensor, goal: Tensor) -> Tensor:
        if self.observation is not None:
            observation = self.observation(observation)
        if self.goal is not None:
            goal = self.goal(goal)
        return self.mlp(torch.cat((observation, goal), dim=-1))


class ValuePair(nn.Module):
    def __init__(self, observation_size: int, goal_size: int, config: GCIVLConfig):
        super().__init__()
        self.heads = nn.ModuleList(
            Network(observation_size, goal_size, 1, config) for _ in range(2)
        )

    def forward(self, observation: Tensor, goal: Tensor) -> tuple[Tensor, Tensor]:
        first, second = (head(observation, goal)[..., 0] for head in self.heads)
        return first, second


class GCIVL(nn.Module):
    def __init__(
        self,
        observation_size: int,
        goal_size: int,
        action_size: int,
        config: GCIVLConfig,
    ):
        super().__init__()
        self.config = config
        self.value = ValuePair(observation_size, goal_size, config)
        self.target = deepcopy(self.value).requires_grad_(False)
        self.actor = Network(observation_size, goal_size, action_size, config)
        if config.normalize_goals:
            self.register_buffer("goal_mean", torch.zeros(goal_size))
            self.register_buffer("goal_scale", torch.ones(goal_size))

    def set_goal_statistics(self, goals: np.ndarray) -> None:
        """Standardize goals by these training goals' per-dimension statistics."""
        self.goal_mean.copy_(tensor(goals.mean(0)))
        self.goal_scale.copy_(tensor(goals.std(0) + 1e-6))

    def normalize(self, goal: Tensor) -> Tensor:
        if not self.config.normalize_goals:
            return goal
        return (goal - self.goal_mean) / self.goal_scale

    def policy(self, observation: Tensor, goal: Tensor) -> Tensor:
        """The mean action, or action logits, for an already normalized goal."""
        return self.actor(observation, goal)

    def forward(self, observation: Tensor, goal: Tensor) -> Tensor:
        return self.policy(observation, self.normalize(goal))

    @torch.no_grad()
    def act(self, observation: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """The mean action clipped to [-1, 1], or the most likely discrete action."""
        output = self(tensor(observation)[None], tensor(goal)[None])[0]
        if self.config.discrete:
            return output.argmax().numpy()
        return output.clamp(-1, 1).numpy()

    @torch.no_grad()
    def update_target(self) -> None:
        for target, online in zip(
            self.target.parameters(), self.value.parameters(), strict=True
        ):
            target.lerp_(online, self.config.tau)


@dataclass(frozen=True)
class GCIVLBatches:
    """Sample OGBench-style value and actor goals from complete trajectories."""

    archive: StateArchive
    config: GCIVLConfig
    seed: tuple[int, ...]
    goal_features: np.ndarray | None = None
    """Goal inputs aligned with archive rows; the observations when omitted."""
    reached: Reached | None = None
    """The task's success test on (states, goal observations), for `success = "task"`."""

    def __call__(self, step: int):
        archive, config = self.archive, self.config
        rng = np.random.default_rng([*self.seed, step])
        size = config.batch_size
        rows = rng.choice(archive.rows, size=size)
        final = archive.ends[np.searchsorted(archive.ends, rows)]
        offsets = rng.geometric(1 - config.discount, size=size)
        trajectory = np.minimum(rows + offsets, final)
        random = rng.integers(len(archive.observations), size=size)
        draw = rng.random(size)
        value_goals = np.where(
            draw < config.value_p_trajectory / (1 - config.value_p_current),
            trajectory,
            random,
        )
        value_goals = np.where(
            rng.random(size) < config.value_p_current, rows, value_goals
        )
        fraction = rng.random(size)
        actor_goals = np.round(
            np.minimum(rows + 1, final) * fraction + final * (1 - fraction)
        ).astype(np.int64)
        observations = archive.observations
        if config.success == "task":
            successes = self.reached(observations[rows], observations[value_goals])
        else:
            successes = rows == value_goals
        successes = successes.astype(np.float32)
        return (
            tensor(observations[rows]),
            tensor(observations[rows + 1]),
            tensor(archive.actions[rows]),
            tensor(self._goals[value_goals]),
            tensor(self._goals[actor_goals]),
            tensor(successes - 1),
            tensor(1 - successes),
        )

    @property
    def _goals(self) -> np.ndarray:
        if self.goal_features is None:
            return self.archive.observations
        return self.goal_features


def gcivl_loss(model: GCIVL, batch):
    """Return error terms whose squared means equal the OGBench value and actor losses."""
    observation, following, action, value_goal, actor_goal, reward, mask = batch
    config = model.config
    value_goal, actor_goal = model.normalize(value_goal), model.normalize(actor_goal)
    model.update_target()
    with torch.no_grad():
        next_first, next_second = model.target(following, value_goal)
        current_first, current_second = model.target(observation, value_goal)
        bootstrap = reward + config.discount * mask * torch.minimum(
            next_first, next_second
        )
        advantage = bootstrap - (current_first + current_second) / 2
        weight = torch.where(advantage >= 0, config.expectile, 1 - config.expectile)
        first_target = reward + config.discount * mask * next_first
        second_target = reward + config.discount * mask * next_second
    first, second = model.value(observation, value_goal)
    with torch.no_grad():
        value = sum(model.value(observation, actor_goal)) / 2
        next_value = sum(model.value(following, actor_goal)) / 2
        scale = torch.clamp(torch.exp(config.alpha * (next_value - value)), max=100.0)
    output = model.policy(observation, actor_goal)
    if config.discrete:
        log_likelihood = (output.log_softmax(-1) * action).sum(-1)
        actor = (scale * -log_likelihood).clamp_min(0).add(1e-8).sqrt()
    else:
        # A unit-variance Gaussian log-likelihood sums half squared errors over actions.
        actor = (scale * action.shape[-1] / 2).sqrt()[:, None] * (output - action)
    return (
        (weight.sqrt() * (first_target - first), None),
        (weight.sqrt() * (second_target - second), None),
        (actor, None),
    )


def fit_gcivl(
    archive: StateArchive,
    action_size: int,
    config: GCIVLConfig,
    *,
    seed: int,
    out: Path,
    goal_features: np.ndarray | None = None,
    reached: Reached | None = None,
    resume: Path | None = None,
) -> GCIVL:
    if goal_features is not None and len(goal_features) != len(archive.observations):
        raise ValueError("Goal features must align with the archive rows")
    if (config.success == "task") != (reached is not None):
        raise ValueError("Pass the task's success test exactly when success is 'task'")
    torch.manual_seed(seed)
    observation_size = archive.observations.shape[-1]
    goals = archive.observations if goal_features is None else goal_features
    model = GCIVL(observation_size, goals.shape[-1], action_size, config)
    if config.normalize_goals:
        model.set_goal_statistics(goals)
    return train_stage(
        model,
        GCIVLBatches(archive, config, (seed, 900), goal_features, reached),
        gcivl_loss,
        steps=config.updates,
        learning_rate=config.learning_rate,
        out=out,
        checkpoint_every=10_000,
        resume=resume,
    )
