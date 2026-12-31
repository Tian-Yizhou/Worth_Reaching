"""Command-line entry point for Worth Reaching experiments."""

import argparse
import json
from pathlib import Path

from worth_reaching.compute import ComputeConfig
from worth_reaching.recipes import (
    abstraction,
    add_abstraction_arguments,
    add_option_arguments,
    completion_recipe,
    realize,
    region_executor,
)
from worth_reaching.tasks.ogbench_manipulation.spec import SCENE, TASKS

EXPERIMENT_MODULES = {
    "gymnasium",
    "h5py",
    "mujoco",
    "numpy",
    "ogbench",
}


def _devices(args: argparse.Namespace) -> dict[str, object]:
    from worth_reaching.models.training import describe

    return describe()


def _task(args: argparse.Namespace):
    from worth_reaching.adapters import adapter

    return adapter(args.env, data_dir=args.data_dir)


def _scene_executor(args: argparse.Namespace) -> dict[str, object]:
    from worth_reaching.evaluation.scene_executor import run
    from worth_reaching.models.gcivl import GCIVLConfig

    return run(
        _task(args),
        args.out,
        GCIVLConfig(updates=args.updates, batch_size=args.batch_size),
        seed=args.seed,
        split=args.eval_split,
        tasks=tuple(dict.fromkeys(args.task)) if args.task is not None else TASKS,
        repeats=args.eval_repeats,
        eval_workers=args.eval_workers,
        resume=args.resume,
    )


def _scene_regions(args: argparse.Namespace) -> dict[str, object]:
    from worth_reaching.evaluation.scene_regions import SceneRegionConfig, run
    from worth_reaching.models.continuous_completion import CompletionConfig
    from worth_reaching.models.gcivl import GCIVLConfig
    from worth_reaching.models.region import RegionConfig

    config = SceneRegionConfig(
        completion=completion_recipe(
            CompletionConfig(max_horizon=SCENE.action_limit), args
        ),
        region=RegionConfig(
            updates=args.region_updates,
            width=args.region_width,
            batch_size=args.region_batch_size,
        ),
        latent_executor=GCIVLConfig(
            updates=args.latent_updates,
            batch_size=args.latent_batch_size,
            normalize_goals=args.latent_normalize_goals,
            success=args.latent_success,
            goal_slots=args.latent_goal_slots,
        ),
        recall_levels=tuple(args.recall_levels),
        region_samples=args.region_samples,
        decoder_windows=args.decoder_windows,
        stages=args.stages,
        sample_repeats=args.sample_repeats,
    )
    return run(
        _task(args),
        args.executor,
        args.out,
        config,
        split=args.eval_split,
        tasks=tuple(dict.fromkeys(args.task or (4, 5))),
        repeats=args.eval_repeats,
        workers=args.eval_workers,
        models_run=args.models,
    )


def _scene_options(args: argparse.Namespace) -> dict[str, object]:
    from worth_reaching.evaluation.options import settings
    from worth_reaching.evaluation.scene_options import SceneOptionConfig, run

    return run(
        _task(args),
        args.regions,
        args.out,
        SceneOptionConfig(**settings(args)),
        split=args.eval_split,
        offset=args.eval_offset,
        tasks=tuple(dict.fromkeys(args.task or (2, 3, 4, 5))),
        repeats=args.eval_repeats,
        workers=args.eval_workers,
        trained=args.trained,
        offline_from=args.offline_from,
        online_from=args.online_from,
        train_tasks=tuple(dict.fromkeys(args.train_task)) if args.train_task else None,
        arm_names=tuple(args.arms) if args.arms else None,
        abstraction=abstraction(args),
        region_executor=region_executor(args),
        realize=realize(args),
    )


def _scene_route_executor(args: argparse.Namespace) -> dict[str, object]:
    from worth_reaching.evaluation.route_executor import run

    return run(
        args.trained,
        args.out,
        _task(args),
        updates=args.updates,
        weighted=not args.unweighted,
        same_updates=args.same_updates,
    )


def _key_chain(args: argparse.Namespace) -> dict[str, object]:
    from worth_reaching.evaluation.key_chain import run
    from worth_reaching.models.key_chain import ChainConfig

    adapter = _task(args)
    return run(
        args.trained,
        args.route,
        args.out,
        adapter,
        split=args.eval_split,
        tasks=tuple(dict.fromkeys(args.task)) if args.task else adapter.tasks,
        repeats=args.eval_repeats,
        workers=args.eval_workers,
        config=ChainConfig(
            reach_updates=args.reach_updates,
            completion_updates=args.completion_updates,
            value_updates=args.value_updates,
            improve_updates=args.improve_updates,
            samples=args.chain_samples,
        ),
        executor_updates=args.executor_updates,
        samples=args.samples,
        models_from=args.models_from,
        executor_from=args.executor_from,
    )


def _deletion(args: argparse.Namespace) -> dict:
    from worth_reaching.adapters import adapter
    from worth_reaching.evaluation.deletion import run

    return run(
        args.source,
        args.out,
        adapter(args.env),
        repeats=args.eval_repeats,
        workers=args.eval_workers,
        tasks=tuple(dict.fromkeys(args.task or TASKS)),
        all_spans=args.all_spans,
    )


def _unified_eval(args: argparse.Namespace) -> dict:
    from worth_reaching.adapters import adapter
    from worth_reaching.evaluation.unified_jepa import evaluate

    return evaluate(
        args.trained,
        args.reference,
        args.out,
        adapter(args.env),
        tasks=tuple(dict.fromkeys(args.task or TASKS)),
        repeats=args.eval_repeats,
        offset=args.eval_offset,
        samples=args.samples,
        workers=args.eval_workers,
    )


def _unified(args: argparse.Namespace) -> dict:
    from worth_reaching.evaluation.unified_jepa import train

    return train(
        args.source,
        args.out,
        _task(args),
        episodes=args.episodes,
        windows=args.windows,
        updates=args.updates,
        batch_size=args.batch_size,
        seed=args.seed,
    )


def _paired_routes(args: argparse.Namespace) -> dict:
    from worth_reaching.evaluation.paired_routes import run

    task = _task(args)
    return run(
        args.trained,
        args.out,
        task,
        reuse=args.reuse,
        held_out_gaps=args.held_out_gaps,
        train_tasks=tuple(args.train_task or task.tasks),
        train_offset=args.train_offset,
        train_repeats=args.train_repeats,
        updates=args.updates,
        offset=args.eval_offset,
        repeats=args.eval_repeats,
        trials=args.trials,
        workers=args.eval_workers,
    )


def _transfer(args: argparse.Namespace) -> dict:
    from worth_reaching.evaluation.transfer import run

    return run(
        args.trained,
        args.out,
        _task(args),
        offset=args.eval_offset,
        repeats=args.eval_repeats,
        trials=args.trials,
        workers=args.eval_workers,
        readout=args.readout,
    )


def _ranking(args: argparse.Namespace) -> dict:
    from worth_reaching.adapters import adapter
    from worth_reaching.evaluation.ranking import run

    return run(
        args.trained,
        args.out,
        adapter(args.env),
        tasks=tuple(dict.fromkeys(args.task or TASKS)),
        offset=args.eval_offset,
        repeats=args.eval_repeats,
        draws=args.draws,
        workers=args.eval_workers,
        screen=args.screen,
        trials=args.trials,
    )


def _trajectory(args: argparse.Namespace) -> dict:
    from worth_reaching.evaluation.trajectory_jepa import run

    return run(
        args.source,
        args.out,
        _task(args),
        episodes=args.episodes,
        windows=args.windows,
        updates=args.updates,
        batch_size=args.batch_size,
        seed=args.seed,
        guided=not (args.imitation_only or args.change_targets),
        change_targets=args.change_targets,
        offset=args.eval_offset,
        draws=args.draws,
        repeats=args.eval_repeats,
        tasks=tuple(dict.fromkeys(args.task or TASKS)),
        reuse=args.reuse,
    )


def _region_graph(args: argparse.Namespace) -> dict:
    from worth_reaching.evaluation.region_graph import run

    return run(
        args.source,
        args.out,
        _task(args),
        episodes=args.episodes,
        region_updates=args.region_updates,
        hop_updates=args.hop_updates,
        seed=args.seed,
        repeats=args.eval_repeats,
        offset=args.eval_offset,
        tasks=tuple(dict.fromkeys(args.task or TASKS)),
        workers=args.eval_workers,
        reuse=args.reuse,
        arms=tuple(args.arm) if args.arm else None,
        flow_updates=args.flow_updates,
        test_from=args.test_from,
        earlier=args.earlier,
    )


def _region_trials(args: argparse.Namespace) -> dict:
    from worth_reaching.evaluation.region_trials import run

    return run(
        args.source,
        args.graph,
        args.out,
        _task(args),
        rounds=args.rounds,
        trial_repeats=args.trial_repeats,
        explore=args.explore,
        updates=args.updates,
        repeats=args.eval_repeats,
        offset=args.eval_offset,
        tasks=tuple(dict.fromkeys(args.task or TASKS)),
        workers=args.workers,
        seed=args.seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="wr",
        description="Worth Reaching reference experiments for OGBench Scene and Cube Double.",
    )
    parser.add_argument(
        "--compute-config",
        type=Path,
        help="Read device settings before loading ML libraries",
    )
    commands = parser.add_subparsers(required=True)
    devices = commands.add_parser(
        "devices", help="Report the devices available for training"
    )
    devices.set_defaults(run=_devices, extra="training")
    executor = commands.add_parser(
        "scene-executor",
        help="Train a GCIVL executor and measure direct success on official tasks",
    )
    executor.add_argument(
        "--data-dir", type=Path, default=Path("results/datasets/ogbench")
    )
    executor.add_argument("--out", type=Path, required=True)
    executor.add_argument("--seed", type=int, default=7)
    executor.add_argument("--updates", type=int, default=1_000_000)
    executor.add_argument("--batch-size", type=int, default=1024)
    executor.add_argument("--task", type=int, choices=TASKS, action="append")
    executor.add_argument("--eval-split", choices=("dev", "test"), default="dev")
    executor.add_argument("--eval-repeats", type=int, default=10)
    executor.add_argument("--eval-workers", type=int, default=10)
    executor.add_argument(
        "--resume", type=Path, help="Continue from a Lightning executor checkpoint"
    )
    executor.set_defaults(run=_scene_executor, extra="ogbench")
    scene_regions = commands.add_parser(
        "scene-regions",
        help="Compare region and point goals in closed loop on manipulation tasks",
    )
    scene_regions.add_argument(
        "--executor",
        type=Path,
        required=True,
        help="A scene-executor run whose GCIVL executor pursues observation goals",
    )
    scene_regions.add_argument(
        "--models",
        type=Path,
        help="Reuse the world model, decoder and latent executor of a scene-regions run",
    )
    scene_regions.add_argument(
        "--data-dir", type=Path, default=Path("results/datasets/ogbench")
    )
    scene_regions.add_argument("--out", type=Path, required=True)
    scene_regions.add_argument("--seed", type=int)
    for name in ("windows", "codec-updates", "predictor-updates", "flow-updates"):
        scene_regions.add_argument(f"--{name}", type=int)
    scene_regions.add_argument("--task", type=int, choices=TASKS, action="append")
    scene_regions.add_argument("--eval-split", choices=("dev", "test"), default="dev")
    scene_regions.add_argument("--eval-repeats", type=int, default=20)
    scene_regions.add_argument("--eval-workers", type=int, default=1)
    scene_regions.add_argument("--latent-updates", type=int, default=1_000_000)
    scene_regions.add_argument("--latent-batch-size", type=int, default=1024)
    scene_regions.add_argument(
        "--latent-normalize-goals",
        action="store_true",
        help="Standardize latent goals by the training encodings' statistics",
    )
    scene_regions.add_argument(
        "--latent-success",
        choices=("row", "task"),
        default="row",
        help="Reward the executor for reaching the goal's archive row or for the "
        "task's success test",
    )
    scene_regions.add_argument(
        "--latent-goal-slots",
        type=int,
        default=0,
        help="Pool latent goals of this many slots by attention (transformer encoder)",
    )
    scene_regions.add_argument("--region-updates", type=int, default=3000)
    scene_regions.add_argument("--region-width", type=int, default=128)
    scene_regions.add_argument("--region-batch-size", type=int, default=64)
    scene_regions.add_argument("--decoder-windows", type=int, default=20000)
    scene_regions.add_argument(
        "--recall-levels", type=float, nargs="+", default=[0.5, 0.75, 0.9]
    )
    scene_regions.add_argument("--region-samples", type=int, default=32)
    scene_regions.add_argument("--stages", type=int, default=1)
    scene_regions.add_argument("--sample-repeats", type=int, default=2)
    scene_regions.set_defaults(run=_scene_regions, extra="ogbench")
    scene_options = commands.add_parser(
        "scene-options",
        help="Plan with latent options and a budget-conditioned value on manipulation tasks",
    )
    scene_options.add_argument(
        "--regions",
        type=Path,
        required=True,
        help="A scene-regions run whose world model and latent executor are reused",
    )
    scene_options.add_argument(
        "--trained",
        type=Path,
        help="Reuse the option values of an earlier scene-options run",
    )
    scene_options.add_argument(
        "--offline-from",
        type=Path,
        help="Reuse the offline value of an earlier scene-options run and repeat "
        "only the online correction",
    )
    scene_options.add_argument(
        "--data-dir", type=Path, default=Path("results/datasets/ogbench")
    )
    scene_options.add_argument("--out", type=Path, required=True)
    scene_options.add_argument("--task", type=int, choices=TASKS, action="append")
    scene_options.add_argument(
        "--train-task",
        type=int,
        choices=TASKS,
        action="append",
        help="Play the online rounds on these tasks (default: the evaluated ones)",
    )
    scene_options.add_argument(
        "--online-from",
        type=Path,
        help="Keep the offline value of an earlier scene-options run and continue its "
        "online value with new rounds",
    )
    scene_options.add_argument(
        "--eval-split",
        choices=("dev", "test", "train"),
        default="dev",
        help="train: the last online round's training resets of each task",
    )
    scene_options.add_argument(
        "--eval-offset",
        type=int,
        default=0,
        help="Skip development reset seeds for matched comparisons",
    )
    scene_options.add_argument("--eval-repeats", type=int, default=20)
    scene_options.add_argument("--eval-workers", type=int, default=1)
    scene_options.add_argument(
        "--arms", nargs="+", help="Evaluate only these arms, e.g. direct_latent"
    )
    add_option_arguments(scene_options)
    add_abstraction_arguments(scene_options)
    scene_options.set_defaults(run=_scene_options, extra="ogbench")
    route_executor = commands.add_parser(
        "scene-route-executor",
        help="Train the executor that follows a chosen subgoal's whole route",
    )
    route_executor.add_argument(
        "--trained",
        type=Path,
        required=True,
        help="A scene-options run with an abstract world model and a realizer",
    )
    route_executor.add_argument("--out", type=Path, required=True)
    route_executor.add_argument(
        "--data-dir", type=Path, default=Path("results/datasets/ogbench")
    )
    route_executor.add_argument("--updates", type=int, default=100_000)
    route_executor.add_argument(
        "--same-updates",
        type=int,
        default=4000,
        help="Updates of the network that finds key changes",
    )
    route_executor.add_argument(
        "--unweighted",
        action="store_true",
        help="Ablation: demonstrations not weighted by contribution",
    )
    route_executor.set_defaults(run=_scene_route_executor, extra="ogbench")
    key_chain = commands.add_parser(
        "key-chain",
        help="Run the reachability baseline that selects record increases in goal reachability",
    )
    key_chain.add_argument(
        "--trained",
        type=Path,
        required=True,
        help="A scene-options run with an abstract world model and a realizer",
    )
    key_chain.add_argument(
        "--route",
        type=Path,
        required=True,
        help="Its scene-route-executor directory (the Same network and key changes)",
    )
    key_chain.add_argument("--out", type=Path, required=True)
    key_chain.add_argument(
        "--data-dir", type=Path, default=Path("results/datasets/ogbench")
    )
    key_chain.add_argument("--task", type=int, action="append")
    key_chain.add_argument("--eval-split", choices=("dev", "test"), default="dev")
    key_chain.add_argument("--eval-repeats", type=int, default=20)
    key_chain.add_argument("--eval-workers", type=int, default=16)
    key_chain.add_argument("--reach-updates", type=int, default=30_000)
    key_chain.add_argument("--completion-updates", type=int, default=60_000)
    key_chain.add_argument("--value-updates", type=int, default=60_000)
    key_chain.add_argument(
        "--improve-updates",
        type=int,
        default=10_000,
        help="Fine-tuning the completion toward the fills the value rates highest",
    )
    key_chain.add_argument(
        "--chain-samples",
        type=int,
        default=2_000_000,
        help="Training samples per model",
    )
    key_chain.add_argument("--executor-updates", type=int, default=100_000)
    key_chain.add_argument(
        "--samples", type=int, default=32, help="Chains sampled per decision"
    )
    key_chain.add_argument("--models-from", type=Path)
    key_chain.add_argument("--executor-from", type=Path)
    key_chain.set_defaults(run=_key_chain, extra="ogbench")
    from worth_reaching.adapters import ADAPTERS

    deletion = commands.add_parser(
        "route-deletion",
        help="Replay frozen first routes and deletions on development starts",
    )
    deletion.add_argument(
        "--source", type=Path, required=True, help="Finished key-chain run"
    )
    deletion.add_argument("--out", type=Path, required=True)
    deletion.add_argument("--task", type=int, choices=TASKS, action="append")
    deletion.add_argument("--eval-repeats", type=int, default=1)
    deletion.add_argument("--eval-workers", type=int, default=1)
    deletion.add_argument(
        "--all-spans",
        action="store_true",
        help="Also delete contiguous multi-point spans",
    )
    deletion.set_defaults(run=_deletion, extra="ogbench")
    compare = commands.add_parser(
        "unified-eval",
        help="Compare imagined and critic rankings on matched development starts",
    )
    for arg in ("trained", "reference", "out"):
        compare.add_argument("--" + arg, type=Path, required=True)
    compare.add_argument("--task", type=int, choices=TASKS, action="append")
    compare.add_argument("--eval-repeats", type=int, default=1)
    compare.add_argument("--eval-offset", type=int, default=0)
    compare.add_argument("--eval-workers", type=int, default=1)
    compare.add_argument(
        "--samples", type=int, default=2, help="Imagined controller draws per route"
    )
    compare.set_defaults(run=_unified_eval, extra="ogbench")
    unified = commands.add_parser(
        "unified-jepa",
        help="Train one bidirectional model for completion and action prediction",
    )
    unified.add_argument("--source", type=Path, required=True)
    unified.add_argument("--out", type=Path, required=True)
    unified.add_argument(
        "--data-dir", type=Path, default=Path("results/datasets/ogbench")
    )
    for name, default in [
        ("episodes", 32),
        ("windows", 8192),
        ("updates", 500),
        ("batch-size", 64),
        ("seed", 7),
    ]:
        unified.add_argument("--" + name, type=int, default=default)
    unified.set_defaults(run=_unified, extra="ogbench")
    paired = commands.add_parser(
        "paired-routes",
        help="Fit a whole-route critic on paired training attempts and evaluate on development resets",
    )
    paired.add_argument("--trained", type=Path, required=True)
    paired.add_argument(
        "--reuse",
        type=Path,
        help="Evaluate a fitted paired-routes run without training",
    )
    paired.add_argument(
        "--held-out-gaps",
        action="store_true",
        help="On held-out tasks, replay a shared history and evaluate fills before a fixed suffix (requires --reuse)",
    )
    paired.add_argument("--out", type=Path, required=True)
    paired.add_argument(
        "--data-dir", type=Path, default=Path("results/datasets/ogbench")
    )
    paired.add_argument("--train-task", type=int, choices=TASKS, action="append")
    for name, default in [
        ("train-offset", 5000),
        ("train-repeats", 4),
        ("updates", 40),
        ("eval-offset", 240),
        ("eval-repeats", 2),
        ("trials", 1),
        ("eval-workers", 1),
    ]:
        paired.add_argument("--" + name, type=int, default=default)
    paired.set_defaults(run=_paired_routes, extra="ogbench")
    transfer = commands.add_parser(
        "transfer-eval",
        help="Compare transferred changes and JEPA completion with a frozen controller",
    )
    transfer.add_argument("--trained", type=Path, required=True)
    transfer.add_argument("--out", type=Path, required=True)
    transfer.add_argument(
        "--data-dir", type=Path, default=Path("results/datasets/ogbench")
    )
    transfer.add_argument(
        "--readout", choices=("predictive", "reach"), default="predictive"
    )
    transfer.add_argument("--eval-offset", type=int, default=0)
    transfer.add_argument("--eval-repeats", type=int, default=1)
    transfer.add_argument("--eval-workers", type=int, default=1)
    transfer.add_argument("--trials", type=int, default=1)
    transfer.set_defaults(run=_transfer, extra="ogbench")
    ranking = commands.add_parser(
        "route-ranking",
        help="Test frozen trajectory ranking and candidate coverage on development starts",
    )
    ranking.add_argument(
        "--trained", type=Path, required=True, help="Fitted trajectory-jepa run"
    )
    ranking.add_argument("--out", type=Path, required=True)
    ranking.add_argument("--task", type=int, choices=TASKS, action="append")
    ranking.add_argument("--eval-offset", type=int, default=0)
    ranking.add_argument(
        "--eval-repeats", type=int, default=1, help="Development starts per task"
    )
    ranking.add_argument("--eval-workers", type=int, default=1)
    ranking.add_argument(
        "--draws", type=int, default=2, help="Use 1 for one route per length"
    )
    ranking.add_argument(
        "--screen", type=int, default=1, help="Selection repeats per candidate"
    )
    ranking.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Independent evaluation repeats per candidate",
    )
    ranking.set_defaults(run=_ranking, extra="ogbench")
    trajectory = commands.add_parser(
        "trajectory-jepa",
        help="Learn masked latent routes and score whole plans from play",
    )
    trajectory.add_argument(
        "--source", type=Path, required=True, help="Frozen offline/ and route/ runs"
    )
    trajectory.add_argument("--out", type=Path, required=True)
    trajectory.add_argument(
        "--data-dir", type=Path, default=Path("results/datasets/ogbench")
    )
    trajectory.add_argument("--task", type=int, choices=TASKS, action="append")
    trajectory.add_argument(
        "--reuse", type=Path, help="Load a fitted trajectory model for evaluation"
    )
    targets = trajectory.add_mutually_exclusive_group()
    targets.add_argument(
        "--change-targets",
        choices=("predictive", "random", "full"),
        help="Pretrain on hidden endpoints and imitate the selected changes, a length-matched random subset or all candidates",
    )
    targets.add_argument(
        "--imitation-only",
        action="store_true",
        help="Disable value-guided training of the proposal",
    )
    for name, default in [
        ("episodes", 32),
        ("windows", 8192),
        ("updates", 500),
        ("batch-size", 64),
        ("draws", 2),
        ("eval-repeats", 0),
        ("eval-offset", 0),
        ("seed", 7),
    ]:
        trajectory.add_argument("--" + name, type=int, default=default)
    trajectory.set_defaults(run=_trajectory, extra="ogbench")
    region = commands.add_parser(
        "region-graph",
        help="Learn key states' successors and their value to a goal from play; plan chains on that graph",
    )
    region.add_argument(
        "--source", type=Path, required=True, help="Frozen offline/ and route/ runs"
    )
    region.add_argument("--out", type=Path, required=True)
    region.add_argument(
        "--data-dir", type=Path, default=Path("results/datasets/ogbench")
    )
    region.add_argument("--task", type=int, choices=TASKS, action="append")
    region.add_argument(
        "--reuse", type=Path, help="Evaluate a fitted region-graph run without training"
    )
    region.add_argument(
        "--arm",
        action="append",
        choices=(
            "direct",
            "successor",
            "graph",
            "time",
            "time-soft",
            "observed",
        ),
        help="Arms to evaluate (default: direct, successor)",
    )
    region.add_argument(
        "--test-from",
        type=Path,
        help="Reuse the region test of an earlier run on the same data",
    )
    region.add_argument(
        "--earlier",
        action="store_true",
        help="Also train the earlier planners' models (graph, time, observed)",
    )
    for name, default in [
        ("episodes", 1000),
        ("region-updates", 20000),
        ("hop-updates", 50000),
        ("flow-updates", 16000),
        ("eval-repeats", 0),
        ("eval-offset", 0),
        ("eval-workers", 8),
        ("seed", 7),
    ]:
        region.add_argument("--" + name, type=int, default=default)
    region.set_defaults(run=_region_graph, extra="ogbench")
    trials = commands.add_parser(
        "region-trials",
        help="Learn each next target's contribution to final success from executor trials",
    )
    trials.add_argument(
        "--source", type=Path, required=True, help="Frozen offline/ and route/ runs"
    )
    trials.add_argument(
        "--graph", type=Path, required=True, help="A fitted region-graph run"
    )
    trials.add_argument("--out", type=Path, required=True)
    trials.add_argument(
        "--data-dir", type=Path, default=Path("results/datasets/ogbench")
    )
    trials.add_argument("--task", type=int, choices=TASKS, action="append")
    trials.add_argument(
        "--explore", type=float, default=0.2, help="Share of exploring decisions"
    )
    for name, default in [
        ("rounds", 2),
        ("trial-repeats", 40),
        ("updates", 1500),
        ("eval-repeats", 0),
        ("eval-offset", 0),
        ("workers", 8),
        ("seed", 7),
    ]:
        trials.add_argument("--" + name, type=int, default=default)
    trials.set_defaults(run=_region_trials, extra="ogbench")
    for command in (
        trials,
        region,
        trajectory,
        unified,
        compare,
        paired,
        transfer,
        ranking,
        deletion,
        executor,
        scene_regions,
        scene_options,
        route_executor,
        key_chain,
    ):
        command.add_argument(
            "--env",
            choices=sorted(ADAPTERS),
            default="scene",
            help="The task, through its adapter (default: scene)",
        )
    for command in (scene_regions,):
        command.add_argument(
            "--config", type=Path, help="TOML completion recipe with a [model] table"
        )
        command.add_argument(
            "--predictor-val-every",
            type=int,
            help="Predictor updates between development checks",
        )
        command.add_argument(
            "--predictor-patience",
            type=int,
            help="Development checks without improvement before stopping",
        )
    args = parser.parse_args()

    try:
        ComputeConfig.load(args.compute_config).apply()
        summary = args.run(args)
    except ModuleNotFoundError as error:
        if error.name in {"lightning", "torch", "torchdata"}:
            parser.error(
                "Add the training (CUDA) or training-cpu extra alongside your experiment extras in uv sync --locked"
            )
        if error.name not in EXPERIMENT_MODULES:
            raise
        parser.error(
            f"Install experiment dependencies with uv sync --locked --extra {args.extra}"
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if hasattr(args, "out"):
        summary = {"run_id": args.out.name, "out": str(args.out), **summary}
    print(json.dumps(summary))
