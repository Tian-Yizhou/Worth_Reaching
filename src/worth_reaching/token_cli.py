"""Command-line interface for the tokenized tasks (BabyAI, Craftax-Classic)."""

import argparse
from dataclasses import replace
from pathlib import Path

from worth_reaching.recipes import (
    abstraction,
    add_abstraction_arguments,
    add_option_arguments,
)

TASK_NAMES = (
    "babyai-keycorridor",
    "babyai-unlockpickup",
    "babyai-keycorridor-large",
    "craftax",
)


def _token_options(args: argparse.Namespace) -> dict[str, object]:
    from worth_reaching.evaluation.options import settings
    from worth_reaching.evaluation.token_options import TASKS, TokenOptionConfig, run
    from worth_reaching.models.continuous_completion import BudgetedCompletionConfig
    from worth_reaching.models.gcivl import GCIVLConfig
    from worth_reaching.models.transformer import TransformerConfig

    task = TASKS[args.task]
    options = settings(args)
    slots = args.slots if args.backbone == "transformer" else 0
    transformer = TransformerConfig(
        width=args.model_width, depth=args.model_depth, slots=args.slots
    )
    config = TokenOptionConfig(
        completion=BudgetedCompletionConfig(
            seed=args.seed,
            windows=args.windows,
            max_horizon=min(args.max_horizon, task.action_limit),
            max_action_budget=task.action_limit,
            latent_size=args.latent_size,
            batch_size=args.batch_size,
            codec_updates=args.codec_updates,
            predictor_updates=args.predictor_updates,
            flow_updates=args.flow_updates,
            outcome_pairs=args.outcome_pairs,
            representation=args.representation,
            backbone=args.backbone,
            tokenizer=task.tokenizer,
            transformer=transformer,
        ),
        executor=GCIVLConfig(
            updates=args.executor_updates,
            batch_size=args.executor_batch_size,
            normalize_goals=True,
            success="task",
            discrete=True,
            goal_slots=slots,
            tokenizer=task.tokenizer if args.executor_tokens else "",
        ),
        **options | {"value": replace(options["value"], slots=slots)},
        max_trajectories=args.max_trajectories,
    )
    if args.realize or args.abstract_from or args.region_executor:
        raise SystemExit(
            "--realize, --abstract-from and --region-executor are Scene-only"
        )
    return run(
        args.task,
        args.out,
        config,
        split=args.eval_split,
        repeats=args.eval_repeats,
        workers=args.eval_workers,
        world_model=args.world_model,
        reuse_executor=args.reuse_executor,
        archive_path=args.archive,
        trained=args.trained,
        arm_names=tuple(args.arms) if args.arms else None,
        abstraction=abstraction(args),
    )


def register_commands(commands) -> None:
    parser = commands.add_parser(
        "token-options",
        help="Train all six stages on a tokenized task and evaluate the option planner",
    )
    parser.add_argument("--task", choices=TASK_NAMES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--world-model",
        type=Path,
        help="Reuse E, P and F from an earlier token-options run",
    )
    parser.add_argument(
        "--reuse-executor",
        action="store_true",
        help="With --world-model, also reuse that run's executor (same recipe), so "
        "only the values change",
    )
    parser.add_argument(
        "--archive", type=Path, help="Use this archive instead of the task's default"
    )
    parser.add_argument(
        "--trained",
        type=Path,
        help="Evaluate the world model, executor and values of an earlier "
        "token-options run with the same recipe, without training",
    )
    parser.add_argument(
        "--arms", nargs="+", help="Evaluate only these arms, e.g. direct_latent"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--backbone", choices=("transformer", "mlp"), default="transformer"
    )
    parser.add_argument(
        "--representation",
        choices=("predictive", "reconstruction"),
        default="predictive",
    )
    parser.add_argument("--latent-size", type=int, default=64)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--model-width", type=int, default=128)
    parser.add_argument("--model-depth", type=int, default=2)
    parser.add_argument("--windows", type=int, default=16000)
    parser.add_argument("--max-horizon", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--codec-updates", type=int, default=20000)
    parser.add_argument("--predictor-updates", type=int, default=20000)
    parser.add_argument("--flow-updates", type=int, default=20000)
    parser.add_argument("--outcome-pairs", type=int, default=200_000)
    parser.add_argument("--max-trajectories", type=int)
    parser.add_argument("--executor-updates", type=int, default=300_000)
    parser.add_argument("--executor-batch-size", type=int, default=1024)
    parser.add_argument(
        "--executor-tokens",
        action="store_true",
        help="Encode the executor's observations with a token Transformer",
    )
    parser.add_argument(
        "--eval-split",
        choices=("dev", "test", "train", "archive"),
        default="dev",
        help="train: the last online round's training resets; archive: the training "
        "demonstrations' resets",
    )
    add_abstraction_arguments(parser)
    parser.add_argument("--eval-repeats", type=int, default=64)
    parser.add_argument("--eval-workers", type=int, default=8)
    add_option_arguments(parser)
    parser.set_defaults(run=_token_options, extra="tokens")
