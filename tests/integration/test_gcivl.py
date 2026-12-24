import gzip
import json
import subprocess
from pathlib import Path

import pytest


def _archive(np, path, seed):
    rng = np.random.default_rng(seed)
    terminals = np.arange(30) % 15 == 14
    actions = rng.uniform(-1, 1, (30, 5)).astype(np.float32)
    actions[terminals] = np.nan
    np.savez(
        path,
        observations=rng.normal(size=(30, 40)).astype(np.float32),
        actions=actions,
        terminals=terminals,
        qpos=np.full((30, 15), np.nan),
        qvel=np.full((30, 14), np.nan),
        button_states=np.full((30, 2), np.nan),
    )


def test_gcivl_batches_label_goals_within_trajectories(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from worth_reaching.data.ogbench import load_state_archive
    from worth_reaching.models.gcivl import GCIVL, GCIVLBatches, GCIVLConfig, gcivl_loss

    _archive(np, tmp_path / "play.npz", 1)
    archive = load_state_archive(
        tmp_path / "play.npz", observation_size=40, action_size=5
    )
    archive.observations[:] = np.arange(30, dtype=np.float32)[:, None]
    config = GCIVLConfig(batch_size=512, width=8, depth=1)
    batch = GCIVLBatches(archive, config, (3,))(0)
    observation, following, action, value_goal, actor_goal, reward, mask = batch
    rows = observation[:, 0].long()
    assert torch.equal(following[:, 0].long(), rows + 1)
    # Rewards are zero exactly when the value goal is the current state.
    at_goal = value_goal[:, 0].long() == rows
    assert torch.equal(reward == 0, at_goal) and torch.equal(mask == 0, at_goal)
    assert 0.1 < at_goal.float().mean() < 0.3
    # Actor goals are later states of the same trajectory.
    final = torch.where(rows < 14, torch.tensor(14), torch.tensor(29))
    goals = actor_goal[:, 0].long()
    assert bool(((goals > rows) & (goals <= final)).all())

    # Goal features replace observations as goals, row for row.
    features = np.arange(30, dtype=np.float32)[:, None] * [2.0, -1.0]
    goals = GCIVLBatches(archive, config, (3,), features)(0)
    np.testing.assert_array_equal(goals[3][:, 0], 2 * batch[3][:, 0])
    np.testing.assert_array_equal(goals[4][:, 1], -batch[4][:, 0])

    model = GCIVL(40, 40, 5, config)
    target = [value.clone() for value in model.target.parameters()]
    terms = gcivl_loss(model, batch)
    assert [error.shape for error, _ in terms] == [(512,), (512,), (512, 5)]
    assert all(
        torch.equal(before, after)
        for before, after in zip(target, model.target.parameters(), strict=True)
    )


def test_gcivl_task_success_labels_goals_by_the_success_test(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from worth_reaching.data.ogbench import load_state_archive
    from worth_reaching.models.gcivl import GCIVLBatches, GCIVLConfig, fit_gcivl

    _archive(np, tmp_path / "play.npz", 1)
    archive = load_state_archive(
        tmp_path / "play.npz", observation_size=40, action_size=5
    )
    archive.observations[:] = np.arange(30, dtype=np.float32)[:, None]

    def reached(states, goals):
        return np.abs(states[..., 0] - goals[..., 0]) <= 2

    config = GCIVLConfig(batch_size=512, width=8, depth=1, success="task")
    batch = GCIVLBatches(archive, config, (3,), None, reached)(0)
    observation, _, _, value_goal, _, reward, mask = batch
    # Any goal the test accepts ends the episode, not only the state's own row.
    near = (observation[:, 0] - value_goal[:, 0]).abs() <= 2
    assert torch.equal(reward == 0, near) and torch.equal(mask == 0, near)
    assert bool((near & (observation[:, 0] != value_goal[:, 0])).any())
    with pytest.raises(ValueError, match="success test"):
        fit_gcivl(archive, 5, config, seed=0, out=tmp_path / "missing")


def test_gcivl_standardizes_goals_by_training_statistics(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from worth_reaching.data.ogbench import load_state_archive
    from worth_reaching.models.gcivl import GCIVL, GCIVLConfig, fit_gcivl
    from worth_reaching.models.training import restore_weights, weights

    _archive(np, tmp_path / "play.npz", 2)
    archive = load_state_archive(
        tmp_path / "play.npz", observation_size=40, action_size=5
    )
    features = np.random.default_rng(0).normal(3.0, 5.0, (30, 4)).astype(np.float32)
    config = GCIVLConfig(updates=2, batch_size=16, width=8, depth=1)
    normalized = GCIVLConfig(
        updates=2, batch_size=16, width=8, depth=1, normalize_goals=True
    )
    model = fit_gcivl(
        archive, 5, normalized, seed=0, out=tmp_path / "norm", goal_features=features
    ).cpu()
    goals = model.normalize(torch.tensor(features)).numpy()
    np.testing.assert_allclose(goals.mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(goals.std(0), 1, atol=1e-4)
    # The statistics travel with the weights; a raw executor's weights are unchanged.
    restored = restore_weights(GCIVL(40, 4, 5, normalized), weights(model))
    assert torch.equal(restored.goal_scale, model.goal_scale)
    raw = GCIVL(40, 4, 5, config)
    assert "goal_mean" not in weights(raw)
    goal = torch.tensor(features[:3])
    assert torch.equal(raw.normalize(goal), goal)


# The Scene command line, one stage per test. Each stage builds on the runs before it,
# which the `stage` fixture builds once per session. Commands that train evaluate every
# arm; commands that check reuse evaluate only the arms they compare.
WORKERS = ("--eval-workers", 32)
REUSED_ARMS = ("--arms", "direct", "direct_latent", "online/fast@0.001")
OPTIONS = (
    "--task", 2, "--eval-repeats", 1, *WORKERS, "--value-updates", 2,
    "--value-options", 64, "--value-heads", 2, "--online-rounds", 1,
    "--online-episodes", 2, "--online-updates", 2, "--samples", 2,
)  # fmt: skip
SMOKE = Path("configs/pointmaze/completion-smoke.toml")
REGIONS = (
    "--latent-updates", 2, "--latent-batch-size", 16, "--region-updates", 2, "--decoder-windows", 8,
    "--task", 2, "--eval-repeats", 1, "--sample-repeats", 1, "--recall-levels", 0.75,
    "--region-samples", 4,
)  # fmt: skip


def _wr(*arguments):
    subprocess.run(["wr", *map(str, arguments)], check=True, capture_output=True)


def _read(path):
    return json.loads(path.read_text())


@pytest.fixture
def scene_executor(stage):
    np = pytest.importorskip("numpy")
    pytest.importorskip("ogbench")
    pytest.importorskip("torch")

    def build(path):
        for suffix, seed in (("", 5), ("-val", 6)):
            _archive(np, path / f"scene-play-v0{suffix}.npz", seed)
        _wr(
            "scene-executor", "--data-dir", path, "--out", path / "executor",
            "--updates", 2, "--batch-size", 16, "--task", 2, "--eval-repeats", 1,
            "--eval-workers", 1,
        )  # fmt: skip

    return stage("gcivl-scene-executor", build)


@pytest.fixture
def scene_regions(stage, scene_executor):
    def build(path):
        _wr(
            "scene-regions", "--executor", scene_executor / "executor", "--data-dir",
            scene_executor, "--out", path / "regions", *REGIONS, "--config", SMOKE,
            *WORKERS,
        )  # fmt: skip

    return stage("gcivl-scene-regions", build) / "regions"


@pytest.fixture
def scene_predictive_regions(stage, scene_executor):
    """Regions whose encoder is trained on the task's success test, which gives the
    completion the outcome head that chain arms need to skip reached points."""

    def build(path):
        config = path / "predictive.toml"
        config.write_text(
            f'{SMOKE.read_text()}representation = "predictive"\noutcome_pairs = 64\n'
        )
        _wr(
            "scene-regions", "--executor", scene_executor / "executor", "--data-dir",
            scene_executor, "--out", path / "regions", *REGIONS, "--config", config,
            "--latent-success", "task", *WORKERS,
        )  # fmt: skip

    return stage("gcivl-scene-predictive-regions", build) / "regions"


@pytest.fixture
def scene_options(stage, scene_executor, scene_regions):
    def build(path):
        _wr(
            "scene-options", "--regions", scene_regions, "--out", path / "options",
            "--data-dir", scene_executor, *OPTIONS,
        )  # fmt: skip

    return stage("gcivl-scene-options", build) / "options"


@pytest.fixture
def scene_posterior(stage, scene_executor, scene_regions, scene_options):
    def build(path):
        _wr(
            "scene-options", "--regions", scene_regions, "--offline-from",
            scene_options, "--out", path / "posterior", "--data-dir", scene_executor,
            *OPTIONS, "--posterior",
        )  # fmt: skip

    return stage("gcivl-scene-posterior", build) / "posterior"


@pytest.mark.slow
def test_scene_executor_cli_trains_and_scores_official_tasks(scene_executor):
    out = scene_executor / "executor"
    manifest = _read(out / "manifest.json")
    assert manifest["executor"]["kind"] == "gcivl"
    assert manifest["evaluation"]["seeds"] == [43001]
    (episode,) = _read(out / "episodes.json")
    assert (episode["task"], episode["seed"]) == (2, 43001)
    assert set(_read(out / "summary.json")["per_task"]) == {"2"}


@pytest.mark.slow
def test_scene_regions_cli_scores_arms_and_reuses_its_models(
    scene_executor, scene_regions, tmp_path
):
    manifest = _read(scene_regions / "manifest.json")
    assert manifest["evaluation"]["tasks"] == [2]
    assert manifest["regions"]["completion"]["max_horizon"] == 750
    summary = _read(scene_regions / "summary.json")
    assert summary["starts"] == 1 and set(summary["per_task"]) == {"2"}
    assert "oracle" not in summary["arms"]
    assert "progress" in summary["arms"]["point_native/forecast"]["target_checks"]
    with gzip.open(scene_regions / "attempts.jsonl.gz", "rt") as stream:
        attempts = [json.loads(line) for line in stream]
    assert len(attempts) == 1 + 2 * len(manifest["arms"])

    reused = tmp_path / "reused"
    _wr(
        "scene-regions", "--executor", scene_executor / "executor", "--models",
        scene_regions, "--data-dir", scene_executor, "--out", reused, *REGIONS,
        "--config", SMOKE, *WORKERS,
    )  # fmt: skip
    assert (
        _read(reused / "manifest.json")["weights_sha256"]
        == (manifest["weights_sha256"])
    )


@pytest.mark.slow
def test_scene_options_cli_trains_values_online(scene_options):
    summary = _read(scene_options / "summary.json")
    assert summary["starts"] == 1 and set(summary["per_task"]) == {"2"}
    assert {"direct", "direct_latent", "online/fast@0.001"} <= set(summary["arms"])
    assert "oracle" not in summary["arms"]
    (round_,) = summary["rounds"]
    # Two training resets, each played by the planner and by uninterrupted goal pursuit.
    assert round_["episodes"] == 4 and "value_range" in round_
    assert round_["goal_pursuit_success"] is not None
    manifest = _read(scene_options / "manifest.json")
    assert manifest["training_resets"]["seeds"] == [63001, 63003]
    assert (scene_options / "executor-attempts.npz").exists() or round_["attempts"] == 0


def _same_arms(run, earlier):
    """The arms a run evaluated, as the earlier run scored them."""
    played = _read(run / "summary.json")["arms"]
    scored = _read(earlier / "summary.json")["arms"]
    assert played == {name: scored[name] for name in played}


@pytest.mark.slow
def test_scene_options_cli_replays_trained_values(
    scene_executor, scene_regions, scene_options, tmp_path
):
    again = tmp_path / "options-again"
    _wr(
        "scene-options", "--regions", scene_regions, "--trained", scene_options,
        "--out", again, "--data-dir", scene_executor, *OPTIONS, "--no-goal-attempts",
        *REUSED_ARMS,
    )  # fmt: skip
    _same_arms(again, scene_options)


@pytest.mark.slow
def test_scene_options_cli_corrects_the_offline_value_by_a_posterior(
    scene_executor, scene_regions, scene_options, scene_posterior, tmp_path
):
    np = pytest.importorskip("numpy")
    from worth_reaching.models.training import load_weights

    manifest = _read(scene_posterior / "manifest.json")
    assert manifest["offline_from"] == str(scene_options)
    assert manifest["recipe"]["online"]["posterior"] is True
    saved, earlier = (
        load_weights(run / "option-weights.pt")
        for run in (scene_posterior, scene_options)
    )
    for name, value in earlier["offline"].items():
        np.testing.assert_array_equal(saved["offline"][name], value)
    assert any(name.startswith("v_posterior.") for name in saved["online"])

    reused = tmp_path / "options-posterior-again"
    _wr(
        "scene-options", "--regions", scene_regions, "--trained", scene_posterior,
        "--out", reused, "--data-dir", scene_executor, *OPTIONS, "--posterior",
        *REUSED_ARMS,
    )  # fmt: skip
    _same_arms(reused, scene_posterior)


@pytest.mark.slow
def test_scene_options_cli_trains_the_goal_head_from_replayed_trials(
    scene_executor, scene_predictive_regions, tmp_path
):
    from worth_reaching.models.training import load_weights

    goal_head = tmp_path / "options-goal-head"
    _wr(
        "scene-options", "--regions", scene_predictive_regions, "--out", goal_head,
        "--data-dir", scene_executor, *OPTIONS, "--posterior", "--goal-head",
        "--trial-share", 1,
    )  # fmt: skip
    (round_,) = _read(goal_head / "summary.json")["rounds"]
    assert round_["goal_trials"] > 0 and round_["trial_environment_steps"] > 0
    saved = load_weights(goal_head / "option-weights.pt")
    assert any(name.startswith("g.") for name in saved["online"])
