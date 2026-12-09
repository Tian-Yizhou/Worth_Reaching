import gzip
import json
import subprocess

import pytest


def _archive(np, path, seed):
    """A two-episode Scene archive in the OGBench layout."""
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


TINY = """[model]
width = 32
latent_size = 8
windows = 64
batch_size = 16
codec_updates = 2
predictor_updates = 2
flow_updates = 2
outcome_pairs = 64
backbone = "transformer"
tokenizer = "scene"
representation = "predictive"

[model.transformer]
width = 16
depth = 1
heads = 2
slots = 2
predictor_depth = 1
flow_depth = 1
"""


def _run(*arguments):
    subprocess.run(["wr", *map(str, arguments)], check=True, capture_output=True)


def test_scene_pipeline_runs_with_the_transformer_world_model(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("ogbench")
    pytest.importorskip("torch")
    for suffix, seed in (("", 5), ("-val", 6)):
        _archive(np, tmp_path / f"scene-play-v0{suffix}.npz", seed)
    (tmp_path / "tiny.toml").write_text(TINY)
    executor, regions, options = (tmp_path / name for name in ("e", "r", "o"))
    common = ("--data-dir", tmp_path, "--task", 2, "--eval-repeats", 1)
    _run(
        "scene-executor", "--out", executor, "--updates", 2, "--batch-size", 16, *common
    )
    _run(
        "scene-regions", "--executor", executor, "--out", regions,
        "--config", tmp_path / "tiny.toml", "--latent-updates", 2,
        "--latent-batch-size", 16, "--latent-goal-slots", 2, "--latent-success", "task",
        "--latent-normalize-goals", "--region-updates", 2, "--decoder-windows", 8,
        "--sample-repeats", 1, "--recall-levels", 0.75, "--region-samples", 4, *common,
    )  # fmt: skip
    completion = json.loads((regions / "manifest.json").read_text())["regions"]
    assert completion["completion"]["backbone"] == "transformer"
    _run(
        "scene-options", "--regions", regions, "--out", options, "--value-updates", 2,
        "--value-options", 64, "--value-heads", 2, "--value-slots", 2,
        "--online-rounds", 1, "--online-episodes", 1, "--online-updates", 2,
        "--samples", 2, *common,
    )  # fmt: skip
    summary = json.loads((options / "summary.json").read_text())
    assert {"direct_latent", "online/fast@0.001"} <= set(summary["arms"])

    # Carry the corrected value to another task: new rounds on Task 3, evaluated on 2.
    carried = tmp_path / "carried"
    _run(
        "scene-options", "--regions", regions, "--out", carried, "--online-from",
        options, "--train-task", 3, "--value-updates", 2, "--value-options", 64,
        "--value-heads", 2, "--value-slots", 2, "--online-rounds", 1,
        "--online-episodes", 1, "--online-updates", 2, "--samples", 2, *common,
    )  # fmt: skip
    manifest = json.loads((carried / "manifest.json").read_text())
    assert manifest["online_from"] == str(options)
    assert manifest["training_resets"]["tasks"] == [3]
    assert manifest["evaluation"]["tasks"] == [2]


def test_scene_two_modules_plan_with_an_abstract_world_model(tmp_path):
    """--abstract trains an abstract world model and a path model on the kept
    scene-regions run, plans with values on abstract latents, follows generated paths
    in restored trials, and reuses both models with --trained."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("ogbench")
    pytest.importorskip("torch")
    for suffix, seed in (("", 5), ("-val", 6)):
        path = tmp_path / f"scene-play-v0{suffix}.npz"
        _archive(np, path, seed)
        data = dict(np.load(path))
        # Hold the cube, buttons and slides within each episode, so that states of an
        # episode pass the success test together.
        observations = data["observations"]
        for episode in (slice(0, 15), slice(15, 30)):
            observations[episode, 19:] = observations[episode.start, 19:]
        np.savez(path, **data)
    (tmp_path / "tiny.toml").write_text(TINY)
    executor, regions, options = (tmp_path / name for name in ("e", "r", "o"))
    common = ("--data-dir", tmp_path, "--task", 2, "--eval-repeats", 1)
    _run(
        "scene-executor", "--out", executor, "--updates", 2, "--batch-size", 16, *common
    )
    _run(
        "scene-regions", "--executor", executor, "--out", regions,
        "--config", tmp_path / "tiny.toml", "--latent-updates", 2,
        "--latent-batch-size", 16, "--latent-goal-slots", 2, "--latent-success", "task",
        "--latent-normalize-goals", "--region-updates", 2, "--decoder-windows", 8,
        "--sample-repeats", 1, "--recall-levels", 0.75, "--region-samples", 4, *common,
    )  # fmt: skip
    values = (
        "--value-updates", 2, "--value-options", 64, "--value-heads", 2,
        "--value-slots", 2, "--samples", 2,
    )  # fmt: skip
    _run(
        "scene-options", "--regions", regions, "--out", options, "--abstract",
        "--abstract-outcome-pairs", 64, "--online-rounds", 1, "--online-episodes", 1,
        "--online-updates", 2, "--goal-head", "--continuation", "policy",
        "--trial-share", 1, "--trial-candidates", 2, *values, *common,
    )  # fmt: skip
    manifest = json.loads((options / "manifest.json").read_text())
    assert manifest["abstraction"]["abstract"]["invariance_weight"] == 10.0
    assert manifest["abstraction"]["path"]["invariance_weight"] == 0.0
    summary = json.loads((options / "summary.json").read_text())
    assert summary["rounds"][0]["trial_environment_steps"] > 0
    assert {"direct_latent", "online/fast_floor@0.001"} <= set(summary["arms"])

    again = tmp_path / "again"
    _run(
        "scene-options", "--regions", regions, "--out", again, "--trained", options,
        "--abstract", "--goal-head", "--continuation", "policy", "--trial-share", 1,
        "--trial-candidates", 2, "--online-rounds", 1, "--online-episodes", 1,
        *values, *common,
    )  # fmt: skip
    assert json.loads((again / "manifest.json").read_text())["abstraction"]["run"] == (
        str(options)
    )
    with pytest.raises(subprocess.CalledProcessError):
        _run(
            "scene-options", "--regions", regions, "--out", tmp_path / "mixed",
            "--trained", options, "--goal-head", "--continuation", "policy",
            "--trial-share", 1, "--trial-candidates", 2, "--online-rounds", 1,
            "--online-episodes", 1, *values, *common,
        )  # fmt: skip

    # The region executor replaces the path model: trained here on the kept abstract
    # world model, then reused with the values.
    region = tmp_path / "region"
    pursuit = ("--goal-head", "--continuation", "policy", "--trial-share", 1,
               "--trial-candidates", 2, "--online-rounds", 1, "--online-episodes", 1,
               "--online-updates", 2)  # fmt: skip
    _run(
        "scene-options", "--regions", regions, "--out", region, "--offline-from",
        options, "--abstract", "--region-executor", "--region-executor-updates", 2,
        "--arrival", 0.5, *pursuit, *values, *common,
    )  # fmt: skip
    manifest = json.loads((region / "manifest.json").read_text())
    assert manifest["region_executor"]["config"]["updates"] == 2
    assert (
        manifest["region_executor"]["goal_size"]
        == (manifest["abstraction"]["abstract"]["latent_size"])
    )
    assert manifest["planner"]["arrival"] == 0.5
    summary = json.loads((region / "summary.json").read_text())
    assert summary["rounds"][0]["trial_environment_steps"] > 0
    _run(
        "scene-options", "--regions", regions, "--out", tmp_path / "region-again",
        "--trained", region, "--abstract", "--region-executor", *pursuit, *values,
        *common,
    )  # fmt: skip
    _run(
        "scene-options", "--regions", regions, "--out", tmp_path / "region-from",
        "--offline-from", options, "--abstract", "--region-executor",
        "--region-executor-from", region, *pursuit, *values, *common,
    )  # fmt: skip
    assert json.loads((tmp_path / "region-from" / "manifest.json").read_text())[
        "region_executor"
    ]["run"] == str(region)
    with pytest.raises(subprocess.CalledProcessError):
        _run(
            "scene-options", "--regions", regions, "--out", tmp_path / "no-region",
            "--trained", region, "--abstract", *pursuit, *values, *common,
        )  # fmt: skip


def test_token_options_trains_all_stages_and_plans_in_babyai(tmp_path):
    pytest.importorskip("minigrid")
    pytest.importorskip("torch")
    from worth_reaching.data.archives import write_state_archive
    from worth_reaching.tasks.babyai.collection import demonstrate

    episodes = [demonstrate("keycorridor", seed, 0.25)[:2] for seed in range(1, 9)]
    write_state_archive(tmp_path / "train.npz", episodes, 7)
    out = tmp_path / "run"
    _run(
        "token-options", "--task", "babyai-keycorridor", "--archive",
        tmp_path / "train.npz", "--out", out, "--latent-size", 8, "--slots", 2,
        "--model-width", 16, "--model-depth", 1, "--windows", 64, "--batch-size", 16,
        "--codec-updates", 2, "--predictor-updates", 2, "--flow-updates", 2,
        "--outcome-pairs", 64, "--max-horizon", 64, "--executor-updates", 2,
        "--executor-batch-size", 16, "--value-updates", 2, "--value-options", 64,
        "--value-heads", 2, "--online-rounds", 1, "--online-episodes", 1,
        "--online-updates", 2, "--samples", 2, "--eval-repeats", 1,
        "--eval-workers", 1, "--posterior",
    )  # fmt: skip
    summary = json.loads((out / "summary.json").read_text())
    assert summary["starts"] == 1 and "direct_latent" in summary["arms"]
    (round_,) = summary["rounds"]
    assert round_["episodes"] == 2
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["recipe"]["executor"]["discrete"] is True
    assert manifest["recipe"]["value"]["slots"] == 2

    # The goal head with restored trials, reusing the world model and the executor.
    again = tmp_path / "goal-head"
    _run(
        "token-options", "--task", "babyai-keycorridor", "--archive",
        tmp_path / "train.npz", "--out", again, "--world-model", out,
        "--reuse-executor", "--latent-size", 8, "--slots", 2,
        "--model-width", 16, "--model-depth", 1, "--windows", 64, "--batch-size", 16,
        "--codec-updates", 2, "--predictor-updates", 2, "--flow-updates", 2,
        "--outcome-pairs", 64, "--max-horizon", 64, "--executor-updates", 2,
        "--executor-batch-size", 16, "--value-updates", 2, "--value-options", 64,
        "--value-heads", 2, "--online-rounds", 1, "--online-episodes", 1,
        "--online-updates", 2, "--samples", 2, "--eval-repeats", 1,
        "--eval-workers", 1, "--posterior", "--goal-head", "--trial-share", 1,
    )  # fmt: skip
    (round_,) = json.loads((again / "summary.json").read_text())["rounds"]
    # Trials from the uninterrupted goal pursuit and from every collecting decision.
    assert round_["goal_trials"] > 0 and round_["trial_environment_steps"] > 0
    assert "goal_head" in round_["value_range"]
    assert (again / "goal-trials.npz").exists()
    assert not (again / "checkpoints" / "executor").exists()
    from worth_reaching.models.training import load_weights

    saved, earlier = (load_weights(run / "weights.pt") for run in (again, out))
    for name, value in earlier["executor"].items():
        assert (saved["executor"][name] == value).all()
    assert any(name.startswith("g.") for name in saved["online"])

    # Two modules: the abstract world model and the path model on the kept full
    # world model and executor, then evaluated again from the trained run.
    shape = (
        "--latent-size", 8, "--slots", 2, "--model-width", 16, "--model-depth", 1,
        "--windows", 64, "--batch-size", 16, "--codec-updates", 2,
        "--predictor-updates", 2, "--flow-updates", 2, "--outcome-pairs", 64,
        "--max-horizon", 64, "--executor-updates", 2, "--executor-batch-size", 16,
        "--value-updates", 2, "--value-options", 64, "--value-heads", 2,
        "--online-rounds", 1, "--online-episodes", 1, "--online-updates", 2,
        "--samples", 2, "--eval-repeats", 1, "--eval-workers", 1, "--goal-head",
        "--continuation", "policy", "--trial-share", 1, "--trial-candidates", 2,
        "--abstract", "--abstract-outcome-pairs", 256,
    )  # fmt: skip
    two = tmp_path / "two-modules"
    _run(
        "token-options", "--task", "babyai-keycorridor", "--archive",
        tmp_path / "train.npz", "--out", two, "--world-model", out,
        "--reuse-executor", *shape,
    )  # fmt: skip
    manifest = json.loads((two / "manifest.json").read_text())
    assert manifest["abstraction"]["abstract"]["invariance_weight"] == 10.0
    (round_,) = json.loads((two / "summary.json").read_text())["rounds"]
    assert round_["trial_environment_steps"] > 0
    trained = tmp_path / "two-modules-again"
    _run(
        "token-options", "--task", "babyai-keycorridor", "--archive",
        tmp_path / "train.npz", "--out", trained, "--trained", two, *shape,
    )  # fmt: skip
    assert json.loads((trained / "manifest.json").read_text())["abstraction"][
        "run"
    ] == str(two)

    # Evaluation only: the same episodes for a selection of arms, plus the arms that
    # keep the goal as the default and snap candidates to archive encodings.
    replay = tmp_path / "replay"
    arms = ["direct_latent", "online/fast@0.001", "online/fast_snap_floor@0.001"]
    _run(
        "token-options", "--task", "babyai-keycorridor", "--archive",
        tmp_path / "train.npz", "--out", replay, "--trained", again,
        "--latent-size", 8, "--slots", 2, "--model-width", 16, "--model-depth", 1,
        "--windows", 64, "--batch-size", 16, "--codec-updates", 2,
        "--predictor-updates", 2, "--flow-updates", 2, "--outcome-pairs", 64,
        "--max-horizon", 64, "--executor-updates", 2, "--executor-batch-size", 16,
        "--value-updates", 2, "--value-options", 64, "--value-heads", 2,
        "--online-rounds", 1, "--online-episodes", 1, "--online-updates", 2,
        "--samples", 2, "--eval-repeats", 1, "--eval-workers", 1, "--posterior",
        "--goal-head", "--trial-share", 1, "--arms", *arms,
    )  # fmt: skip
    replay_manifest = json.loads((replay / "manifest.json").read_text())
    assert list(replay_manifest["arms"]) == arms and replay_manifest["bank"] > 0
    assert replay_manifest["trained_run"] == str(again)
    assert not (replay / "weights.pt").exists()

    def rows(run):
        with gzip.open(run / "attempts.jsonl.gz", "rt") as stream:
            return {
                row["arm"]: (row["success"], row["steps"])
                for row in map(json.loads, stream)
            }

    replayed, played = rows(replay), rows(again)
    assert set(replayed) == set(arms)
    for arm in arms[:2]:
        assert replayed[arm] == played[arm]

    # Policy iteration: a greedy planner episode per training reset fits V; restored
    # decisions also try the candidates ranked above the goal.
    iterated = tmp_path / "policy"
    arms = ["direct_latent", "offline/fast_floor@0.001", "online/fast_floor@0.001"]
    _run(
        "token-options", "--task", "babyai-keycorridor", "--archive",
        tmp_path / "train.npz", "--out", iterated, "--world-model", out,
        "--reuse-executor", "--latent-size", 8, "--slots", 2,
        "--model-width", 16, "--model-depth", 1, "--windows", 64, "--batch-size", 16,
        "--codec-updates", 2, "--predictor-updates", 2, "--flow-updates", 2,
        "--outcome-pairs", 64, "--max-horizon", 64, "--executor-updates", 2,
        "--executor-batch-size", 16, "--value-updates", 2, "--value-options", 64,
        "--value-heads", 2, "--online-rounds", 1, "--online-episodes", 1,
        "--online-updates", 2, "--samples", 2, "--eval-repeats", 1,
        "--eval-workers", 1, "--goal-head", "--continuation", "policy",
        "--trial-share", 1, "--trial-candidates", 3, "--direct-first",
        "--arms", *arms,
    )  # fmt: skip
    summary = json.loads((iterated / "summary.json").read_text())
    assert set(summary["arms"]) == set(arms)
    (round_,) = summary["rounds"]
    assert round_["episodes"] == 3 and round_["greedy_success"] is not None
    assert round_["planner_returns"] > 0 and round_["goal_trials"] > 0
    # Generation 0 is the executor's direct pursuit: V fits the goal trials first.
    assert round_["v_fitted_on"] == "goal_trials"
    saved = load_weights(iterated / "weights.pt")["online"]
    assert not any(name.startswith("v_posterior.") for name in saved)
