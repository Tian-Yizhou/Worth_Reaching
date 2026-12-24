"""Configure, correct, record and summarize option-planner runs in any task.

A task supplies the environment, the executor and the bounds. This module holds what
the Maze2D and Scene runs share: the online-correction rounds that continue fitting the
option value on the executor's attempts, the arms that compare the offline and
corrected values with and without shorter-budget proposals, and the per-arm summary.

Under policy iteration (`--continuation policy`) each round also plays the collecting
planner greedily, with the goal as its default (`floor`), on the same training resets;
its returns alone fit the next generation's V.
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from worth_reaching.models.option_value import (
    NEVER,
    HindsightOptions,
    OptionAttempts,
    OptionValue,
    OptionValueConfig,
    Returns,
    fit_option_value,
    goal_trials,
    value_range,
)
from worth_reaching.models.training import restore_weights, weights
from worth_reaching.planning.options import OptionPlanner, PlannerConfig

DIRECT, ORACLE, DIRECT_LATENT = "direct", "oracle", "direct_latent"
OFFLINE, ONLINE = "offline", "online"
COLLECT, COLLECT_GOAL, COLLECT_GREEDY = "collect", "collect_goal", "collect_greedy"
ATTEMPTS_FILE = "executor-attempts.npz"
TRIALS_FILE = "goal-trials.npz"


@dataclass(frozen=True, slots=True)
class OnlineConfig:
    rounds: int = 3
    episodes: int = 256
    """Training resets per round."""
    explore: float = 0.2
    """Probability of pursuing a uniformly drawn sampled candidate at a decision."""
    goal_attempts: bool = True
    """Also play every training reset pursuing the encoded terminal goal for the whole
    budget without interruption, so the value learns the goal option's own outcome
    rather than a bootstrap after an early switch."""
    updates: int = 50_000
    """Value updates per round, continuing from the previous value."""
    online_share: float = 0.5
    """Share of each batch drawn from the executor's attempts."""
    posterior: bool = False
    """Freeze the offline V as a prior and fit a posterior V on the planner's own
    choices, from which every backup then bootstraps (see `models.option_value`)."""
    trial_share: float = 0.0
    """Training only, with a goal head: the share of the collecting planner's decisions
    from which the environment is restored to try the goal uninterrupted, and, when the
    value chose a subgoal there, to commit to that subgoal and then try the goal."""
    trial_stride: int = 8
    """Every `trial_stride`-th state of an uninterrupted goal pursuit is a goal trial."""
    trial_candidates: int = 1
    """Sampled candidates held for their whole duration from each restored decision:
    the subgoal the value chose there, then the highest-ranked others valued above the
    goal, so the candidates a maximum would pick learn their real landings."""
    direct_first: bool = False
    """Under policy iteration, fit V in round 0 on the executor's goal trials rather
    than the planner's returns, so generation 0 is the executor's direct pursuit, not
    the demonstrator's outcomes that offline V fits."""

    def __post_init__(self) -> None:
        if (
            min(self.episodes, self.updates, self.trial_stride, self.trial_candidates)
            < 1
            or self.rounds < 0
            or not 0 <= self.explore <= 1
            or not 0 < self.online_share <= 1
            or not 0 <= self.trial_share <= 1
        ):
            raise ValueError(
                "Use non-negative rounds, positive episodes and updates, and shares "
                "in (0, 1]"
            )


@dataclass(frozen=True, slots=True)
class OptionRunConfig:
    value: OptionValueConfig = field(default_factory=OptionValueConfig)
    online: OnlineConfig = field(default_factory=OnlineConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    fast_budgets: tuple[float, ...] = (1.0, 0.5, 0.25)
    """Budget fractions for the arms that also propose faster routes."""
    eval_costs: tuple[float, ...] = (0.0, 0.001)
    """Time costs evaluated with the full planner; collection and ablations use the
    last."""
    surprise_quantile: float = 0.95
    bank: int = 200_000
    """Encoded archive states the snapping arms choose from."""
    chain_budgets: tuple[float, ...] = (1.0, 0.6, 0.4, 0.25, 0.15)
    """Budget fractions the chain arms propose whole chains under."""
    chain_samples: int = 32
    """Chains sampled per budget fraction at a decision."""

    def __post_init__(self) -> None:
        if self.online.trial_share > 0 and not self.value.goal_head:
            raise ValueError("Restored trials fit the goal head: use --goal-head")
        if self.iterates and self.online.posterior:
            raise ValueError(
                "Policy iteration replaces the posterior V: drop --posterior"
            )
        if self.online.direct_first and not self.iterates:
            raise ValueError("--direct-first needs --continuation policy")
        if (
            not self.eval_costs
            or not set(self.eval_costs) <= set(self.value.time_costs)
            or not 0 < self.surprise_quantile < 1
            or self.bank < 1
            or not self.chain_budgets
            or self.chain_samples < 1
        ):
            raise ValueError(
                "Evaluate time costs the value was trained on, with a surprise "
                "quantile in (0, 1)"
            )

    @property
    def recipe(self) -> dict:
        """The settings that determine the trained values."""
        settings = {
            "value": asdict(self.value),
            "online": asdict(self.online),
            "collection": asdict(self.collection),
        }
        return json.loads(json.dumps(settings))

    @property
    def iterates(self) -> bool:
        """Whether V is fitted by policy iteration on the planner's own returns."""
        return self.value.continuation == "policy"

    @property
    def collection(self) -> PlannerConfig:
        """The collecting planner; under policy iteration it keeps the goal as its
        default, as the planner whose value V learns does."""
        return replace(
            self.planner,
            time_cost=self.eval_costs[-1],
            proposal_budgets=self.fast_budgets,
            explore=self.online.explore,
            floor=self.iterates,
        )

    def collection_arms(self, surprise: float) -> dict[str, "Arm"]:
        """The planner that collects attempts and, if enabled, uninterrupted goal
        pursuit on the same training resets; under policy iteration also the same
        planner without exploration, whose returns fit V."""
        result: dict[str, Arm] = {
            COLLECT: (ONLINE, replace(self.collection, surprise=surprise))
        }
        if self.online.goal_attempts:
            result[COLLECT_GOAL] = (
                ONLINE,
                replace(
                    self.planner,
                    time_cost=self.eval_costs[-1],
                    subgoals=False,
                    interrupt=False,
                ),
            )
        if self.iterates:
            result[COLLECT_GREEDY] = (
                ONLINE,
                replace(self.collection, surprise=surprise, explore=0.0),
            )
        return result


Arm = tuple[str, PlannerConfig | str]
"""The value an arm plans with, and its planner settings or a bound's name."""


def option_arms(
    config: OptionRunConfig, bounds: tuple[str, ...], *, floor: bool = False
) -> dict[str, Arm]:
    """Bounds, direct latent pursuit, both values with and without faster routes, and
    ablations of the corrected value with faster routes. The random-first and
    commit-first arms measure the value's calibration with and without selection at
    the first decision. With `floor`, the corrected value with faster routes also
    plays with the goal as the default, with candidates snapped to archive encodings
    (the task's planner needs a bank), and with both; and the offline value with the
    goal as the default (under policy iteration, the first generation's planner)."""
    planner, cost = config.planner, config.eval_costs[-1]
    fast = replace(planner, time_cost=cost, proposal_budgets=config.fast_budgets)
    result: dict[str, Arm] = {bound: (ONLINE, bound) for bound in bounds}
    result[DIRECT_LATENT] = (ONLINE, replace(planner, time_cost=cost, subgoals=False))
    for value in (OFFLINE, ONLINE):
        for setting in config.eval_costs:
            result[f"{value}/options@{setting:g}"] = (
                value,
                replace(planner, time_cost=setting),
            )
        result[f"{value}/fast@{cost:g}"] = (value, fast)
    result[f"online/fast_no_goal@{cost:g}"] = (
        ONLINE,
        replace(fast, goal_candidate=False),
    )
    result[f"online/fast_no_interrupt@{cost:g}"] = (
        ONLINE,
        replace(fast, interrupt=False),
    )
    result[f"online/fast_fixed_duration@{cost:g}"] = (ONLINE, replace(fast, slots=(0,)))
    result[f"online/fast_random_first@{cost:g}"] = (
        ONLINE,
        replace(fast, explore_first=True),
    )
    result[f"online/fast_commit_first@{cost:g}"] = (
        ONLINE,
        replace(fast, commit_first=True),
    )
    result[f"online/fast_random_commit_first@{cost:g}"] = (
        ONLINE,
        replace(fast, explore_first=True, commit_first=True),
    )
    if floor:
        for name, change in (
            ("floor", {"floor": True}),
            ("snap", {"snap": True}),
            ("snap_floor", {"snap": True, "floor": True}),
        ):
            result[f"online/fast_{name}@{cost:g}"] = (ONLINE, replace(fast, **change))
        # Last, so that the earlier arms keep their random streams.
        result[f"offline/fast_floor@{cost:g}"] = (OFFLINE, replace(fast, floor=True))
    if config.value.goal_head:
        # Whole chains valued by their hops (docs/chain-planner.md); after every
        # other arm for the same reason.
        chain = replace(
            planner,
            time_cost=cost,
            proposal_budgets=config.chain_budgets,
            samples=config.chain_samples,
            chain=True,
        )
        result[f"offline/chain@{cost:g}"] = (OFFLINE, chain)
        result[f"online/chain@{cost:g}"] = (ONLINE, chain)
        follow = replace(chain, follow=True)
        result[f"offline/chain_follow@{cost:g}"] = (OFFLINE, follow)
        result[f"online/chain_follow@{cost:g}"] = (ONLINE, follow)
        # An ablation of the chain planner: the single long-range value after the
        # current point.
        direct = replace(follow, chain_value="direct")
        result[f"offline/chain_direct@{cost:g}"] = (OFFLINE, direct)
        # The option planner with its long-range estimates replaced by chain values
        # (docs/chain-planner.md): its candidates, floor and execution, unchanged.
        valued = replace(fast, floor=True, chain_values=True)
        result[f"offline/fast_floor_chain@{cost:g}"] = (OFFLINE, valued)
        result[f"online/fast_floor_chain@{cost:g}"] = (ONLINE, valued)
        # Chains of key changes, from a completion trained on them.
        events = replace(follow, events=True)
        result[f"offline/chain_events@{cost:g}"] = (OFFLINE, events)
        # The single-step planner with a value trained by dynamic programming over
        # subgoals (docs/value-dp.md); its candidates, floor and execution unchanged.
        dp = replace(fast, floor=True, dp="reach_g")
        result[f"offline/dp_floor@{cost:g}"] = (OFFLINE, dp)
        result[f"offline/dp_floor_reach@{cost:g}"] = (
            OFFLINE,
            replace(dp, dp="reach_dp"),
        )
        result[f"offline/dp_floor_oneshot@{cost:g}"] = (
            OFFLINE,
            replace(dp, dp_goal="oneshot"),
        )
    if floor:
        # The single-step planner whose chosen subgoal is followed along its whole
        # route by the route executor (models/route_executor.py); it shares the
        # stream of `offline/fast_floor` (see `stream_index`).
        result[f"offline/fast_floor_route@{cost:g}"] = (
            OFFLINE,
            replace(fast, floor=True, route=True),
        )
    return result


def stream_index(arms: dict[str, Arm], name: str) -> int:
    """The arm's random stream: its place among all arms. An arm that follows whole
    routes shares the stream of the same planner without them, so both make the same
    decisions until their executors differ: a paired comparison."""
    value, setting = arms[name]
    if not isinstance(setting, str) and setting.route:
        plain = replace(setting, route=False)
        name = next(
            other
            for other, (kept, configured) in arms.items()
            if kept == value and configured == plain
        )
    return list(arms).index(name)


def select_arms(arms: dict[str, Arm], names: tuple[str, ...] | None) -> dict[str, Arm]:
    """The named arms, in their usual order, or all that need no further model: the
    key-change, DP-valued and route arms plan with models an ordinary run does not
    train.

    Workers should still receive every arm: an arm's random stream depends on its
    place among all arms, so a selection replays the same episodes."""
    if not names:
        return {
            name: (value, setting)
            for name, (value, setting) in arms.items()
            if isinstance(setting, str)
            or not (setting.events or setting.dp or setting.route)
        }
    unknown = set(names) - set(arms)
    if unknown:
        raise ValueError(f"Unknown arms: {', '.join(sorted(unknown))}")
    return {name: arm for name, arm in arms.items() if name in names}


def archive_bank(
    encode: Callable[[np.ndarray], np.ndarray],
    observations: np.ndarray,
    size: int,
    seed: int,
) -> np.ndarray:
    """Encodings of a fixed random subset of archive states, for snapping candidates."""
    rng = np.random.default_rng([seed, 7400])
    rows = rng.choice(
        len(observations), size=min(size, len(observations)), replace=False
    )
    return np.ascontiguousarray(encode(observations[np.sort(rows)]), dtype=np.float32)


Collect = Callable[
    [OptionValue, int], tuple[list[dict], list[OptionAttempts], list[Returns]]
]
"""Play one round of training resets with a value; return rows, attempts and returns:
goal trials and the greedy planner's (each row counts its trial steps under
`trial_steps`)."""


def correct(
    collect: Collect,
    offline: OptionValue,
    options: HindsightOptions,
    latents: np.ndarray,
    limit: int,
    config: OptionRunConfig,
    *,
    seed: Callable[[int], int],
    out: Path,
    start: OptionValue | None = None,
) -> tuple[OptionValue, list[dict]]:
    """Collect the executor's attempts in rounds and continue fitting the value.

    Goal trials accumulate over rounds, since direct pursuit does not change. Under
    policy iteration, V fits only the latest round's greedy planner returns: the
    planner that the current Q ranks options for. `start` continues an earlier
    correction's value (on other tasks) instead of the offline one; its attempts
    are not carried over."""
    online = config.online
    if start is not None and online.posterior:
        raise ValueError("Continue an earlier correction without --posterior")
    value = restore_weights(
        OptionValue(latents.shape[-1], limit, config.value),
        weights(offline if start is None else start),
    )
    if online.posterior:
        value.split_posterior()
    gathered: list[OptionAttempts] = []
    tried: list[Returns] = []
    rounds = []
    for index in range(online.rounds):
        rows, collected, played = collect(value.eval(), index)
        gathered += collected
        tried += played
        attempts = OptionAttempts.concatenate(gathered)
        everything = Returns.concatenate(tried) if tried else None
        trials = everything.where(~everything.planner) if everything else None
        returns = own = None
        if config.iterates:
            latest = Returns.concatenate(played) if played else None
            own = latest.where(latest.planner) if latest else None
            # Generation 0 can be the executor's direct pursuit: this round's trials.
            direct = online.direct_first and index == 0
            returns = latest.where(~latest.planner) if direct and latest else own
            if returns is None or not len(returns):
                raise ValueError("Policy iteration needs returns to fit V on")
        rounds.append(_round(index, rows, attempts, trials, own))
        if returns is not None:
            rounds[-1]["v_fitted_on"] = "goal_trials" if direct else "planner_returns"
        value = fit_option_value(
            options,
            latents,
            limit,
            config.value,
            seed=seed(index),
            out=out / "checkpoints" / f"value-round-{index}",
            attempts=attempts,
            online_share=online.online_share,
            model=value,
            updates=online.updates,
            trials=trials if config.value.goal_head else None,
            returns=returns,
        )
        rounds[-1]["value_range"] = value_range(
            value.eval(), options, latents, config.eval_costs[-1]
        )
    if gathered:
        attempts = OptionAttempts.concatenate(gathered)
        np.savez_compressed(
            out / ATTEMPTS_FILE,
            **{name: getattr(attempts, name) for name in OptionAttempts.__slots__},
        )
    if tried:
        trials = Returns.concatenate(tried)
        np.savez_compressed(
            out / TRIALS_FILE,
            **{name: getattr(trials, name) for name in Returns.__slots__},
        )
    return value.eval(), rounds


def _round(
    index: int,
    rows: list[dict],
    attempts: OptionAttempts,
    trials: Returns | None = None,
    returns: Returns | None = None,
) -> dict:
    """Collection statistics; success and choices are those of the exploring planner's
    episodes. Steps spent in restored trials are counted apart from the episodes'
    own."""
    goal_rows = [row for row in rows if row["arm"] == COLLECT_GOAL]
    greedy_rows = [row for row in rows if row["arm"] == COLLECT_GREEDY]
    environment_steps = sum(row["steps"] for row in rows)
    trial_steps = sum(row.get("trial_steps", 0) for row in rows)
    episodes = len(rows)
    rows = [row for row in rows if row["arm"] == COLLECT]
    successes = [row["first_success_step"] for row in rows if row["success"]]
    decisions = sum(row["decisions"] for row in rows)
    return {
        "round": index,
        "episodes": episodes,
        "environment_steps": environment_steps,
        "goal_pursuit_success": float(np.mean([row["success"] for row in goal_rows]))
        if goal_rows
        else None,
        "success": float(np.mean([row["success"] for row in rows])),
        "mean_first_success_step": float(np.mean(successes)) if successes else None,
        "goal_choice_share": sum(row["goal_choices"] for row in rows) / decisions
        if decisions
        else None,
        "attempts": len(attempts),
        "attempt_arrival_share": float(np.mean(attempts.first < NEVER)),
        "attempt_by_value_share": float(np.mean(attempts.chosen)),
        "trial_environment_steps": trial_steps,
        "goal_trials": len(trials) if trials is not None else 0,
        "goal_trial_success": float(np.mean(trials.first < NEVER))
        if trials is not None and len(trials)
        else None,
        "greedy_success": float(np.mean([row["success"] for row in greedy_rows]))
        if greedy_rows
        else None,
        "planner_returns": len(returns) if returns is not None else 0,
        "planner_return_success": float(np.mean(returns.first < NEVER))
        if returns is not None and len(returns)
        else None,
    }


def settings(args: argparse.Namespace) -> dict:
    """`OptionRunConfig` fields from the options of `recipes.add_option_arguments`."""
    return {
        "value": OptionValueConfig(
            updates=args.value_updates,
            options=args.value_options,
            heads=args.value_heads,
            slots=args.value_slots,
            time_costs=tuple(args.time_costs),
            goal_head=args.goal_head,
            continuation=args.continuation,
        ),
        "online": OnlineConfig(
            rounds=args.online_rounds,
            episodes=args.online_episodes,
            explore=args.explore,
            goal_attempts=args.goal_attempts,
            updates=args.online_updates,
            posterior=args.posterior,
            trial_share=args.trial_share,
            trial_candidates=args.trial_candidates,
            direct_first=args.direct_first,
        ),
        "planner": PlannerConfig(
            samples=args.samples,
            risk=args.risk,
            margin=args.margin,
            arrival=args.arrival,
        ),
        "fast_budgets": tuple(args.fast_budgets),
        "eval_costs": tuple(args.eval_costs),
    }


def record(arm: str, seed: int, task, policy, success: bool, steps: int, first):
    row = {
        "arm": arm,
        "seed": seed,
        "task": task,
        "success": bool(success),
        "first_success_step": first,
        "steps": steps,
    }
    if isinstance(policy, OptionPlanner):
        decisions = policy.log.decisions
        # Count only what happened before the first success.
        before = [d for d in decisions if first is None or d["step"] < first]
        row |= {
            "generations": policy.log.generations,
            "switches": policy.log.switches,
            "triggers": policy.log.triggers,
            "decisions": len(before),
            "goal_choices": sum(d["goal"] for d in before),
            "mean_duration": float(np.mean([d["duration"] for d in before]))
            if before
            else None,
            "mean_value": float(np.mean([d["value"] for d in before]))
            if before
            else None,
            "mean_goal_gap": float(
                np.mean([d["value"] - d["goal_value"] for d in gaps])
            )
            if (gaps := [d for d in before if d["goal_value"] is not None])
            else None,
            "first_decision": decisions[0] if decisions else None,
            "decision_log": decisions,
            "switch_log": policy.log.switch_log,
            "commit_end": policy.log.commit_end,
        }
    return row


def attempts(
    policy: OptionPlanner, trajectory: np.ndarray, goal: np.ndarray, first, limit: int
) -> OptionAttempts | None:
    """The options an episode pursued until its first success, with their outcomes.

    `trajectory[t]` is the observation after `t` actions and `first` the action count at
    the first success. An option started at step `s` and replaced at step `e` covers
    observations `s + 1` to `e`; the one that contains the success stops there.

    An interrupted option is the option with the duration it ran. The option that
    reached the goal keeps the duration it was commanded: "pursue `z` for at most `k`"
    succeeded after `d ≤ k` actions. Recording `d` instead would teach the value that an
    option commanded for the whole budget always fails, since only failures run that
    long.
    """
    pursued = policy.log.pursued
    if not pursued:
        return None
    starts = np.array([entry[0] for entry in pursued])
    commanded = np.array([entry[2] for entry in pursued])
    by_value = np.array([entry[3] for entry in pursued], dtype=bool)
    stop = NEVER if first is None else first
    ends = np.minimum(np.append(starts[1:], len(trajectory) - 1), stop)
    keep = np.flatnonzero((starts < stop) & (ends > starts))
    if not len(keep):
        return None
    starts, ends, commanded = starts[keep], ends[keep], commanded[keep]
    latents = np.stack([entry[1] for entry in pursued])[keep]
    encode = policy.completion.encode_observations
    arrived = (starts < stop) & (stop <= ends)
    return OptionAttempts(
        encode(trajectory[starts]),
        np.repeat(encode(goal[None]), len(starts), axis=0),
        latents.astype(np.float32),
        encode(trajectory[ends]),
        np.where(arrived, np.maximum(commanded, stop - starts), ends - starts).astype(
            np.int32
        ),
        (limit - starts).astype(np.int32),
        np.where(arrived, stop - starts, NEVER).astype(np.int32),
        by_value[keep],
    )


Step = Callable[[np.ndarray], tuple[np.ndarray, bool, bool]]
"""One action in the environment: (observation, success, done)."""


def pursue(step: Step, act, observation, latent, actions: int):
    """The executor pursues one latent for at most `actions` actions, stopping at the
    first success or the episode's end; returns observations, success step and done."""
    trajectory = [observation]
    for count in range(1, actions + 1):
        observation, success, done = step(act(observation, latent))
        trajectory.append(observation)
        if success:
            return np.stack(trajectory), count, True
        if done:
            return np.stack(trajectory), None, True
    return np.stack(trajectory), None, False


@dataclass(frozen=True, slots=True)
class Branch:
    """A collecting planner's decision, kept to be tried again from its state."""

    step: int
    snapshot: object
    observation: np.ndarray
    latent: np.ndarray
    duration: int
    subgoal: bool
    """The value chose a sampled subgoal here (not the goal, not exploration)."""
    others: tuple = ()
    """The other sampled candidates valued above the goal here, best first, as
    (latent, duration) pairs."""
    history: tuple = ()
    """The planner's history at the decision, for a follower's path model."""


def branch_point(policy: OptionPlanner, snapshot, observation) -> Branch:
    """The planner's latest decision, kept with the environment's state before it,
    with the sampled candidates its value ranked above the goal."""
    decision = policy.log.decisions[-1]
    option = policy.current.option
    options, utility = policy.cache, policy.ranked
    goals = [index for index, other in enumerate(options) if other.goal]
    bar = utility[goals[0]] if goals else -np.inf
    others = tuple(
        (options[index].latent, int(options[index].duration))
        for index in np.argsort(-utility, kind="stable")
        if not options[index].goal
        and options[index] is not option
        and utility[index] > bar
    )
    return Branch(
        decision["step"],
        snapshot,
        observation,
        option.latent,
        int(option.duration),
        not decision["goal"] and not decision["explored"],
        others,
        tuple(policy.history),
    )


def restored_trials(
    branches: list[Branch],
    restore: Callable[[object], None],
    step: Step,
    act,
    encode,
    goal: np.ndarray,
    limit: int,
    stride: int,
    candidates: int = 1,
    follower=None,
) -> tuple[list[OptionAttempts], list[Returns], int]:
    """From each kept decision state: pursue the goal uninterrupted for the remaining
    budget; where the value chose a subgoal, commit to it for its whole duration (an
    attempt with its real landing), then pursue the goal from the landing; and commit
    to the next-ranked candidates valued above the goal, up to `candidates` subgoals in
    all, each an attempt with its real landing. Returns the attempts, the goal trials
    and the environment steps spent. With a `follower`, a subgoal is pursued along a
    generated path and the goal by its full encoding."""
    target = encode(goal[None])[0]
    pursued = target if follower is None else follower.encode(goal)
    attempts, trials, spent = [], [], 0

    def commit(branch, latent, duration, remaining, order=0):
        restore(branch.snapshot)
        commanded = min(duration, remaining)
        executor = (
            act
            if follower is None
            else follower.pursuer(
                branch.history, latent, commanded, branch.step * 64 + order
            )
        )
        trajectory, first, done = pursue(
            step, executor, branch.observation, latent, commanded
        )
        ran = len(trajectory) - 1
        states = encode(np.stack([branch.observation, trajectory[-1]]))
        attempts.append(
            OptionAttempts(
                states[:1],
                target[None],
                np.asarray(latent, np.float32)[None],
                states[1:],
                np.array([commanded if first else ran], np.int32),
                np.array([remaining], np.int32),
                np.array([first if first else NEVER], np.int32),
                np.zeros(1, dtype=bool),
            )
        )
        return trajectory, first, done, ran

    for branch in branches:
        remaining = limit - branch.step
        restore(branch.snapshot)
        trajectory, first, _ = pursue(step, act, branch.observation, pursued, remaining)
        spent += len(trajectory) - 1
        trials.append(goal_trials(encode, trajectory, goal, first, remaining, stride))
        if branch.subgoal:
            trajectory, first, done, ran = commit(
                branch, branch.latent, branch.duration, remaining
            )
            spent += ran
            if first is None and not done and ran < remaining:
                follow, reached, _ = pursue(
                    step, act, trajectory[-1], pursued, remaining - ran
                )
                spent += len(follow) - 1
                trials.append(
                    goal_trials(encode, follow, goal, reached, remaining - ran, stride)
                )
        for order, (latent, duration) in enumerate(
            branch.others[: candidates - branch.subgoal], start=1
        ):
            spent += commit(branch, latent, duration, remaining, order)[3]
    return attempts, trials, spent


def branching(online: OnlineConfig | None, arm: str, key: int):
    """Whether to keep each of an episode's decisions for restored trials: only the
    collecting planner's, each with probability `trial_share`."""
    share = 0.0 if online is None or arm != COLLECT else online.trial_share
    if share <= 0:
        return None
    from worth_reaching.models.training import stream_seed

    rng = np.random.default_rng(stream_seed(key, 7400))
    return lambda: bool(rng.random() < share)


def collect_episode(
    arm: str,
    policy,
    trajectory: np.ndarray,
    goal: np.ndarray,
    first,
    limit: int,
    online: OnlineConfig | None,
    branches: list[Branch] = (),
    restore=None,
    step: Step | None = None,
    act=None,
    follower=None,
) -> tuple[list[OptionAttempts], list[Returns], int]:
    """What one training episode teaches the value: the planner's attempts, goal
    trials along an uninterrupted goal pursuit (with a goal head), the greedy
    planner's returns (under policy iteration), and the restored trials from kept
    decisions. Returns them with the trial steps spent."""
    found = attempts(policy, trajectory, goal, first, limit)
    collected = [found] if found is not None else []
    trials: list[Returns] = []
    stride = online.trial_stride if online is not None else 8
    encode = policy.completion.encode_observations
    if arm == COLLECT_GOAL and getattr(policy.value, "g", None) is not None:
        trials.append(goal_trials(encode, trajectory, goal, first, limit, stride))
    if arm == COLLECT_GREEDY:
        trials.append(
            goal_trials(encode, trajectory, goal, first, limit, stride, planner=True)
        )
    spent = 0
    if branches:
        more, tried, spent = restored_trials(
            list(branches),
            restore,
            step,
            act,
            encode,
            goal,
            limit,
            stride,
            online.trial_candidates if online is not None else 1,
            follower,
        )
        collected += more
        trials += tried
    return collected, trials, spent


def _mean(values) -> float | None:
    """Mean over the episodes that have a value."""
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def summarize(rows: list[dict], *, bootstrap_seed: int = 20) -> dict:
    """Per-arm success and timing, with start-paired differences from direct (and
    from direct latent pursuit; tasks without a direct controller have only that)."""
    by_arm: dict[str, dict[tuple, dict]] = {}
    for row in rows:
        by_arm.setdefault(row["arm"], {})[(row["task"] or 0, row["seed"])] = row
    # Every arm plays the same starts; a selection of arms may lack both bounds.
    starts = sorted(next(iter(by_arm.values())))
    draws = np.random.default_rng(bootstrap_seed).integers(
        len(starts), size=(2000, len(starts))
    )

    def success(name):
        return np.array([by_arm[name][start]["success"] for start in starts], float)

    direct = success(DIRECT) if DIRECT in by_arm else None
    oracle = success(ORACLE) if ORACLE in by_arm and direct is not None else None
    arms = {}
    for name, grouped in sorted(by_arm.items()):
        trials = [grouped[start] for start in starts]
        value = success(name)
        firsts = [t["first_success_step"] for t in trials if t["success"]]
        summary = {
            "success": float(value.mean()),
            "mean_first_success_step": float(np.mean(firsts)) if firsts else None,
        }
        if "generations" in trials[0]:
            decisions = sum(t["decisions"] for t in trials)
            durations = [t["mean_duration"] for t in trials if t["mean_duration"]]
            summary |= {
                "generations_per_episode": float(
                    np.mean([t["generations"] for t in trials])
                ),
                "switches_per_episode": float(np.mean([t["switches"] for t in trials])),
                "triggers_per_episode": {
                    cause: float(np.mean([t["triggers"].get(cause, 0) for t in trials]))
                    for cause in sorted({c for t in trials for c in t["triggers"]})
                },
                "goal_choice_share": sum(t["goal_choices"] for t in trials) / decisions
                if decisions
                else None,
                "mean_chosen_duration": float(np.mean(durations))
                if durations
                else None,
                "mean_chosen_value": _mean(t["mean_value"] for t in trials),
                "mean_gap_over_goal": _mean(t["mean_goal_gap"] for t in trials),
            }
        for reference in (DIRECT, DIRECT_LATENT):
            if name == reference or reference not in by_arm:
                continue
            delta = value - success(reference)
            summary[f"difference_from_{reference}"] = float(delta.mean())
            summary[f"difference_from_{reference}_bootstrap_95"] = np.quantile(
                delta[draws].mean(axis=1), (0.025, 0.975)
            ).tolist()
        if oracle is not None and name not in (DIRECT, ORACLE):
            gap = oracle.mean() - direct.mean()
            summary["share_of_oracle_gap"] = (
                float((value.mean() - direct.mean()) / gap) if gap > 0 else None
            )
        arms[name] = summary
    return {"starts": len(starts), "arms": arms}
