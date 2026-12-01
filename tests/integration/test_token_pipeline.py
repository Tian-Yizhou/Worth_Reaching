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
