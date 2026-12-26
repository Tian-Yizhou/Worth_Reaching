"""Resolve model recipes from task defaults, TOML and CLI flags."""

import argparse
import tomllib
from dataclasses import fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from worth_reaching.models.completion import TrainingConfig
    from worth_reaching.models.continuous_completion import CompletionConfig

Recipe = TypeVar("Recipe", bound="TrainingConfig | CompletionConfig")


def completion_recipe(defaults: Recipe, args: argparse.Namespace) -> Recipe:
    """Apply explicit CLI settings last. The runner owns horizon and input schema."""
    names = {field.name for field in fields(defaults)} - {
        "max_horizon",
        "max_action_budget",
        "predictor_stopping",
    }
    stopping = defaults.predictor_stopping
    values = {name: getattr(defaults, name) for name in names}
    values.update(
        predictor_val_every=stopping.val_every, predictor_patience=stopping.patience
    )
    if args.config is not None:
        with args.config.open("rb") as stream:
            recipe = tomllib.load(stream)
        if set(recipe) != {"model"} or not isinstance(recipe["model"], dict):
            raise ValueError("Expected a [model] table in the completion recipe")
        for name, value in recipe["model"].items():
            if name not in values:
                raise ValueError(f"Unknown model setting: {name}")
            expected = type(values[name])
            if expected is float and type(value) is int:
                value = float(value)
            if isinstance(value, dict) and hasattr(
                values[name], "__dataclass_fields__"
            ):
                # A nested table, such as [model.transformer].
                value = expected(**value)
            if type(value) is not expected:
                raise ValueError(f"model.{name} requires {expected.__name__}")
            values[name] = value
    values.update(
        {
            name: vars(args)[name]
            for name in values
            if getattr(args, name, None) is not None
        }
    )
    stopping = replace(
        stopping,
        val_every=values.pop("predictor_val_every"),
        patience=values.pop("predictor_patience"),
    )
    return replace(defaults, **values, predictor_stopping=stopping)


def add_option_arguments(parser: argparse.ArgumentParser) -> None:
    """Options for the value, the online rounds and the planner."""
    parser.add_argument("--value-updates", type=int, default=200_000)
    parser.add_argument("--value-options", type=int, default=1_000_000)
    parser.add_argument("--value-heads", type=int, default=4)
    parser.add_argument(
        "--value-slots",
        type=int,
        default=0,
        help="Pool slot-structured latents by attention before the value heads",
    )
    parser.add_argument(
        "--time-costs",
        type=float,
        nargs="+",
        default=[0.0, 0.0005, 0.001, 0.002],
        help="Per-action costs the value is trained on",
    )
    parser.add_argument(
        "--eval-costs",
        type=float,
        nargs="+",
        default=[0.0, 0.001],
        help="Time costs evaluated; ablations use the last",
    )
    parser.add_argument(
        "--online-rounds",
        type=int,
        default=3,
        help="Rounds of executor attempts on training resets that correct the value",
    )
    parser.add_argument("--online-episodes", type=int, default=256)
    parser.add_argument("--online-updates", type=int, default=50_000)
    parser.add_argument(
        "--explore",
        type=float,
        default=0.2,
        help="Probability of pursuing a random candidate at a decision while collecting",
    )
    parser.add_argument(
        "--goal-attempts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also pursue the terminal goal uninterrupted on every training reset",
    )
    parser.add_argument(
        "--posterior",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Online, freeze the offline V as a prior and bootstrap from a posterior V "
        "fitted on the planner's own choices",
    )
    parser.add_argument(
        "--goal-head",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Value the terminal goal with its own head fitted on outcomes",
    )
    parser.add_argument(
        "--continuation",
        choices=("max", "v", "goal", "policy"),
        default="max",
        help="With --goal-head, what a subgoal's backup continues with at its landing: "
        "max(V, G), V, G, or V fitted on the greedy planner's own returns (policy "
        "iteration; replaces --posterior)",
    )
    parser.add_argument(
        "--trial-share",
        type=float,
        default=0.0,
        help="Training only, with --goal-head: share of collecting decisions from which "
        "the environment is restored to try the goal and the chosen subgoal",
    )
    parser.add_argument(
        "--trial-candidates",
        type=int,
        default=1,
        help="Training only: sampled candidates held for their duration from each "
        "restored decision, the chosen subgoal and then the highest-ranked others "
        "valued above the goal",
    )
    parser.add_argument(
        "--direct-first",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="With --continuation policy, fit V in round 0 on the executor's goal "
        "trials, so generation 0 is the executor's direct pursuit",
    )
    parser.add_argument(
        "--fast-budgets",
        type=float,
        nargs="+",
        default=[1.0, 0.5, 0.25],
        help="Budget fractions under which the fast arms also propose routes",
    )
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument(
        "--risk",
        type=float,
        default=0.0,
        help="Rank candidates by mean + risk x spread across value heads",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=1.0,
        help="Value change, in spreads, that triggers a switch or new candidates",
    )
    parser.add_argument(
        "--arrival",
        type=float,
        default=None,
        help="Decide anew once the world model's outcome head gives at least this "
        "probability that the current subgoal has been reached (needs --abstract)",
    )


def abstraction(args: argparse.Namespace):
    """The abstract world model's settings, or None without --abstract."""
    if not args.abstract:
        return None
    from worth_reaching.evaluation.abstraction import AbstractConfig

    return AbstractConfig(
        invariance_weight=args.invariance_weight,
        outcome_pairs=args.abstract_outcome_pairs,
        equivalent_draws=args.abstract_outcome_pairs,
        across_draws=args.abstract_across_draws,
        source=args.abstract_from,
        latent_size=args.abstract_latent_size,
        slots=args.abstract_slots,
        reach_slots=args.abstract_reach_slots,
        entity_pool=args.abstract_entity_pool,
        encoder_horizon=args.abstract_encoder_horizon,
        tokenizer=args.abstract_tokenizer,
    )


def realize(args: argparse.Namespace):
    """The realizer's settings, or None without --realize."""
    if not args.realize:
        return None
    from worth_reaching.evaluation.realization import RealizeConfig
    from worth_reaching.models.realization import RealizationConfig, TrackerConfig

    return RealizeConfig(
        realization=RealizationConfig(updates=args.realize_flow_updates),
        tracker=TrackerConfig(updates=args.realize_tracker_updates),
        replan=args.realize_replan or None,
        source=args.realize_from,
        route=args.realize_route,
    )


def region_executor(args: argparse.Namespace):
    """The region executor's settings, or None without --region-executor."""
    if not args.region_executor:
        return None
    from worth_reaching.evaluation.abstraction import RegionExecutorConfig

    return RegionExecutorConfig(
        updates=args.region_executor_updates, source=args.region_executor_from
    )


def add_abstraction_arguments(command) -> None:
    command.add_argument(
        "--abstract",
        action="store_true",
        help="Add an abstract world model for subgoals and values and a path model "
        "the executor follows to each chosen subgoal (trained here, or kept from the "
        "reused run)",
    )
    command.add_argument(
        "--invariance-weight",
        type=float,
        default=10.0,
        help="Weight pulling together states the success test cannot tell apart",
    )
    command.add_argument(
        "--abstract-outcome-pairs",
        type=int,
        default=2_000_000,
        help="Labeled outcome pairs (and drawn equivalent pairs) for the abstract "
        "encoder",
    )
    command.add_argument(
        "--abstract-across-draws",
        type=int,
        default=20_000_000,
        help="Pairs of any two archive states drawn to find more that the success "
        "test cannot tell apart, across episodes (0: same-episode pairs only)",
    )
    command.add_argument(
        "--abstract-latent-size",
        type=int,
        default=0,
        help="The abstract encoder's latent size (0: the full model's)",
    )
    command.add_argument(
        "--abstract-slots",
        type=int,
        default=0,
        help="The abstract encoder's latent slots (0: the full model's)",
    )
    command.add_argument(
        "--abstract-reach-slots",
        type=int,
        default=0,
        help="Leading slots of the abstract latent that form the reach part: own "
        "pooling of the detached trunk, trained by the outcome term only; latent "
        "prediction reads the other slots (0: one shared latent)",
    )
    command.add_argument(
        "--abstract-entity-pool",
        action="store_true",
        help="With a reach part, the free slots pool the token embeddings before "
        "any cross-token attention",
    )
    command.add_argument(
        "--abstract-encoder-horizon",
        type=int,
        default=0,
        help="Longest offset the abstract encoder's latent prediction is trained on "
        "(0: the world model's horizon)",
    )
    command.add_argument(
        "--abstract-tokenizer",
        default="",
        help="The abstract encoder's tokenizer (empty: the full model's)",
    )
    command.add_argument(
        "--abstract-from",
        type=Path,
        help="Reuse the abstract world model in this directory's world-models.pt, "
        "trained on the same full model with the same settings",
    )
    command.add_argument(
        "--realize",
        action="store_true",
        help="With --abstract, realize each chosen subgoal as a trajectory in the "
        "state space and follow it with a tracker, instead of following a latent path",
    )
    command.add_argument(
        "--realize-from",
        type=Path,
        help="Reuse the realization model and tracker saved in this directory",
    )
    command.add_argument(
        "--realize-route",
        type=Path,
        help="With --realize, a route executor saved by scene-route-executor: the "
        "route arms follow each chosen subgoal's whole route with it",
    )
    command.add_argument(
        "--realize-flow-updates",
        type=int,
        default=100_000,
        help="Updates of the realization model when it is trained here",
    )
    command.add_argument(
        "--realize-tracker-updates",
        type=int,
        default=100_000,
        help="Updates of the tracker when it is trained here",
    )
    command.add_argument(
        "--realize-replan",
        type=int,
        default=16,
        help="Realize the trajectory again from the current state every this many "
        "steps (0: never)",
    )
    command.add_argument(
        "--region-executor",
        action="store_true",
        help="With --abstract, pursue abstract subgoals and the goal with an executor "
        "of abstract goals instead of following generated paths",
    )
    command.add_argument(
        "--region-executor-updates",
        type=int,
        default=1_000_000,
        help="Updates of the region executor when it is trained here",
    )
    command.add_argument(
        "--region-executor-from",
        type=Path,
        help="Reuse the region executor saved in this directory",
    )
