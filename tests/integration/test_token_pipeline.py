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


# The pipelines here run one stage per test. Each stage builds on the runs before it,
# which the `stage` fixture builds once per session. Commands that train evaluate every
# arm; commands that check reuse evaluate only the arms they assert on.
WORKERS = ("--eval-workers", 32)
COMMON = ("--task", 2, "--eval-repeats", 1, *WORKERS)
REGIONS = (
    "--latent-updates", 2, "--latent-batch-size", 16, "--latent-goal-slots", 2,
    "--latent-success", "task", "--latent-normalize-goals", "--region-updates", 2,
    "--decoder-windows", 8, "--sample-repeats", 1, "--recall-levels", 0.75,
    "--region-samples", 4,
)  # fmt: skip
VALUES = (
    "--value-updates", 2, "--value-options", 64, "--value-heads", 2,
    "--value-slots", 2, "--samples", 2,
)  # fmt: skip
PURSUIT = (
    "--goal-head", "--continuation", "policy", "--trial-share", 1,
    "--trial-candidates", 2, "--online-rounds", 1, "--online-episodes", 1,
    "--online-updates", 2,
)  # fmt: skip


def _run(*arguments):
    subprocess.run(["wr", *map(str, arguments)], check=True, capture_output=True)


def _read(path):
    return json.loads(path.read_text())


def _scene_regions(path, np, *, held):
    """Scene archives, an executor and regions with the tiny transformer config.

    With `held`, the cube, buttons and slides stay fixed within each episode, so that
    states of an episode pass the success test together."""
    for suffix, seed in (("", 5), ("-val", 6)):
        archive = path / f"scene-play-v0{suffix}.npz"
        _archive(np, archive, seed)
        if held:
            data = dict(np.load(archive))
            observations = data["observations"]
            for episode in (slice(0, 15), slice(15, 30)):
                observations[episode, 19:] = observations[episode.start, 19:]
            np.savez(archive, **data)
    (path / "tiny.toml").write_text(TINY)
    _run(
        "scene-executor", "--out", path / "e", "--updates", 2, "--batch-size", 16,
        "--data-dir", path, *COMMON,
    )  # fmt: skip
    _run(
        "scene-regions", "--executor", path / "e", "--out", path / "r", "--config",
        path / "tiny.toml", *REGIONS, "--data-dir", path, *COMMON,
    )  # fmt: skip


def _scene_imports():
    np = pytest.importorskip("numpy")
    pytest.importorskip("ogbench")
    pytest.importorskip("torch")
    return np


# The Scene pipeline with the transformer world model.


@pytest.fixture
def transformer_regions(stage):
    np = _scene_imports()
    return stage(
        "transformer-regions", lambda path: _scene_regions(path, np, held=False)
    )


@pytest.fixture
def transformer_options(stage, transformer_regions):
    data = transformer_regions

    def build(path):
        _run(
            "scene-options", "--regions", data / "r", "--out", path / "o",
            "--online-rounds", 1, "--online-episodes", 1, "--online-updates", 2,
            *VALUES, "--data-dir", data, *COMMON,
        )  # fmt: skip

    return stage("transformer-options", build) / "o"


@pytest.mark.slow
def test_scene_pipeline_runs_with_the_transformer_world_model(
    transformer_regions, transformer_options
):
    completion = _read(transformer_regions / "r" / "manifest.json")["regions"]
    assert completion["completion"]["backbone"] == "transformer"
    summary = _read(transformer_options / "summary.json")
    assert {"direct_latent", "online/fast@0.001"} <= set(summary["arms"])


@pytest.mark.slow
def test_corrected_values_carry_to_another_task(
    transformer_regions, transformer_options, tmp_path
):
    """New rounds on Task 3 from the corrected value, evaluated on Task 2."""
    data, carried = transformer_regions, tmp_path / "carried"
    _run(
        "scene-options", "--regions", data / "r", "--out", carried, "--online-from",
        transformer_options, "--train-task", 3, "--online-rounds", 1,
        "--online-episodes", 1, "--online-updates", 2, *VALUES, "--data-dir", data,
        *COMMON, "--arms", "direct_latent", "online/fast@0.001",
    )  # fmt: skip
    manifest = _read(carried / "manifest.json")
    assert manifest["online_from"] == str(transformer_options)
    assert manifest["training_resets"]["tasks"] == [3]
    assert manifest["evaluation"]["tasks"] == [2]


@pytest.mark.slow
def test_the_scene_stages_run_cube_double_through_its_adapter(tmp_path):
    """The executor, the regions run without evaluation and the planner with an
    abstract world model take Cube Double with --env; its episodes end at 500."""
    np = _scene_imports()
    for suffix, seed in (("", 5), ("-val", 6)):
        rng = np.random.default_rng(seed)
        observations = rng.normal(size=(30, 37)).astype(np.float32)
        # The cubes stay put within an episode, so its states pass the success test
        # together.
        observations[:15, 19:], observations[15:, 19:] = observations[0, 19:], 0
        np.savez(
            tmp_path / f"cube-double-play-v0{suffix}.npz",
            observations=observations,
            actions=rng.uniform(-1, 1, (30, 5)).astype(np.float32),
            terminals=np.arange(30) % 15 == 14,
        )
    (tmp_path / "tiny.toml").write_text(
        TINY.replace('tokenizer = "scene"', 'tokenizer = "cube-double"')
    )
    cube = ("--env", "cube-double", "--data-dir", tmp_path)
    _run(
        "scene-executor", "--out", tmp_path / "e", "--updates", 2, "--batch-size", 16,
        *cube, *COMMON,
    )  # fmt: skip
    _run(
        "scene-regions", "--executor", tmp_path / "e", "--out", tmp_path / "r",
        "--config", tmp_path / "tiny.toml", *REGIONS, *cube, "--eval-repeats", 0,
    )  # fmt: skip
    _run(
        "scene-options", "--regions", tmp_path / "r", "--out", tmp_path / "o",
        "--abstract", "--abstract-outcome-pairs", 64, "--online-rounds", 0, *VALUES,
        *cube, *COMMON, "--arms", "direct", "offline/fast_floor@0.001",
        # An abstract encoder of its own structure: a reach part, entity pooling, a
        # shorter prediction horizon and the indexed cube tokens.
        "--abstract-slots", 2, "--abstract-reach-slots", 1, "--abstract-entity-pool",
        "--abstract-encoder-horizon", 12, "--abstract-tokenizer",
        "cube-double-indexed",
    )  # fmt: skip
    for run in ("e", "r", "o"):
        assert (
            _read(tmp_path / run / "manifest.json")["environment"] == "cube-double-v0"
        )
    assert "arms" not in _read(tmp_path / "r" / "summary.json")
    manifest = _read(tmp_path / "o" / "manifest.json")
    assert manifest["evaluation"]["action_limit"] == 500
    assert manifest["evaluation"]["seeds"] == [43001]
    summary = _read(tmp_path / "o" / "summary.json")
    assert set(summary["arms"]) == {"direct", "offline/fast_floor@0.001"}
    abstract = manifest["abstraction"]["abstract"]
    assert abstract["encoder_horizon"] == 12
    assert abstract["tokenizer"] == "cube-double-indexed"
    assert abstract["transformer"]["reach_slots"] == 1
    assert abstract["transformer"]["entity_pool"]


# Two modules: an abstract world model plans with values on abstract latents, and a
# path model, a region executor or a realizer follows the chosen subgoals.

ABSTRACT_ARMS = ("--arms", "direct_latent", "online/fast_floor@0.001")


@pytest.fixture
def abstract_regions(stage):
    np = _scene_imports()
    return stage("abstract-regions", lambda path: _scene_regions(path, np, held=True))


@pytest.fixture
def abstract_options(stage, abstract_regions):
    data = abstract_regions

    def build(path):
        _run(
            "scene-options", "--regions", data / "r", "--out", path / "o",
            "--abstract", "--abstract-outcome-pairs", 64, *PURSUIT, *VALUES,
            "--data-dir", data, *COMMON,
        )  # fmt: skip

    return stage("abstract-options", build) / "o"


@pytest.fixture
def region_executor(stage, abstract_regions, abstract_options):
    data = abstract_regions

    def build(path):
        _run(
            "scene-options", "--regions", data / "r", "--out", path / "region",
            "--offline-from", abstract_options, "--abstract", "--region-executor",
            "--region-executor-updates", 2, "--arrival", 0.5, *PURSUIT, *VALUES,
            "--data-dir", data, *COMMON,
        )  # fmt: skip

    return stage("region-executor", build) / "region"


@pytest.fixture
def realizer(stage, abstract_regions, abstract_options):
    """A realization and tracker saved beside their entry, fitted in process: episodes
    here are too short for the default spans."""
    from worth_reaching.data.ogbench import load_state_archive
    from worth_reaching.evaluation.abstraction import load_abstraction
    from worth_reaching.evaluation.realization import (
        RealizeConfig,
        fit_realizer,
        save_realizer,
    )
    from worth_reaching.evaluation.scene_options import load_regions
    from worth_reaching.models.realization import RealizationConfig, TrackerConfig
    from worth_reaching.tasks.ogbench_manipulation.spec import ACTION_SIZE, SCENE

    def build(path):
        entry = _read(abstract_options / "manifest.json")["abstraction"]
        abstract, _ = load_abstraction(entry, load_regions(abstract_regions / "r")[0])
        archive = load_state_archive(
            abstract_regions / "scene-play-v0.npz",
            observation_size=SCENE.observation_size,
            action_size=ACTION_SIZE,
        )
        tiny = RealizeConfig(
            realization=RealizationConfig(
                keyframes=4, min_span=4, max_span=12, width=32, depth=1, heads=2,
                updates=2, batch_size=8, flow_steps=2,
            ),
            tracker=TrackerConfig(
                reach=4, width=32, layers=1, updates=2, batch_size=16
            ),
            replan=4,
        )  # fmt: skip
        saved = path / "realizer"
        save_realizer(
            saved,
            *fit_realizer(archive, abstract, tiny, seed=0, out=saved),
            tiny,
            entry,
        )

    return stage("realizer", build) / "realizer"


@pytest.mark.slow
def test_scene_two_modules_plan_with_an_abstract_world_model(abstract_options):
    """--abstract trains an abstract world model and a path model on the kept
    scene-regions run, plans with values on abstract latents and follows generated
    paths in restored trials."""
    manifest = _read(abstract_options / "manifest.json")
    assert manifest["abstraction"]["abstract"]["invariance_weight"] == 10.0
    assert manifest["abstraction"]["path"]["invariance_weight"] == 0.0
    summary = _read(abstract_options / "summary.json")
    assert summary["rounds"][0]["trial_environment_steps"] > 0
    assert {"direct_latent", "online/fast_floor@0.001"} <= set(summary["arms"])


@pytest.mark.slow
def test_scene_two_modules_are_reused_together(
    abstract_regions, abstract_options, tmp_path
):
    """--trained reuses both models, and only with --abstract."""
    data, again = abstract_regions, tmp_path / "again"
    reuse = (
        "--trained", abstract_options, "--goal-head", "--continuation", "policy",
        "--trial-share", 1, "--trial-candidates", 2, "--online-rounds", 1,
        "--online-episodes", 1, *VALUES, "--data-dir", data, *COMMON, *ABSTRACT_ARMS,
    )  # fmt: skip
    _run("scene-options", "--regions", data / "r", "--out", again, "--abstract", *reuse)
    assert _read(again / "manifest.json")["abstraction"]["run"] == str(abstract_options)
    with pytest.raises(subprocess.CalledProcessError):
        _run(
            "scene-options",
            "--regions",
            data / "r",
            "--out",
            tmp_path / "mixed",
            *reuse,
        )


@pytest.mark.slow
def test_a_region_executor_replaces_the_path_model(region_executor):
    """The region executor is trained on the kept abstract world model."""
    manifest = _read(region_executor / "manifest.json")
    assert manifest["region_executor"]["config"]["updates"] == 2
    assert (
        manifest["region_executor"]["goal_size"]
        == (manifest["abstraction"]["abstract"]["latent_size"])
    )
    assert manifest["planner"]["arrival"] == 0.5
    summary = _read(region_executor / "summary.json")
    assert summary["rounds"][0]["trial_environment_steps"] > 0


@pytest.mark.slow
def test_the_region_executor_is_reused_with_the_values(
    abstract_regions, abstract_options, region_executor, tmp_path
):
    data = abstract_regions
    rest = (*PURSUIT, *VALUES, "--data-dir", data, *COMMON, *ABSTRACT_ARMS)
    _run(
        "scene-options", "--regions", data / "r", "--out", tmp_path / "region-again",
        "--trained", region_executor, "--abstract", "--region-executor", *rest,
    )  # fmt: skip
    _run(
        "scene-options", "--regions", data / "r", "--out", tmp_path / "region-from",
        "--offline-from", abstract_options, "--abstract", "--region-executor",
        "--region-executor-from", region_executor, *rest,
    )  # fmt: skip
    assert _read(tmp_path / "region-from" / "manifest.json")["region_executor"][
        "run"
    ] == str(region_executor)
    with pytest.raises(subprocess.CalledProcessError):
        _run(
            "scene-options", "--regions", data / "r", "--out", tmp_path / "no-region",
            "--trained", region_executor, "--abstract", *rest,
        )  # fmt: skip


@pytest.mark.slow
def test_a_realizer_replaces_the_path_model(
    abstract_regions, abstract_options, realizer, tmp_path
):
    """A saved realizer is reused with the offline value, and a run trained with it is
    not reused without it."""
    data, realized = abstract_regions, tmp_path / "realized"
    _run(
        "scene-options", "--regions", data / "r", "--out", realized, "--offline-from",
        abstract_options, "--abstract", "--realize", "--realize-from", realizer,
        "--realize-replan", 4, "--arrival", 0.5, *PURSUIT, *VALUES, "--data-dir",
        data, *COMMON,
    )  # fmt: skip
    manifest = _read(realized / "manifest.json")
    assert manifest["realizer"]["run"] == str(realizer)
    assert manifest["realizer"]["replan"] == 4
    assert manifest["abstraction"]["run"] == str(abstract_options)
    summary = _read(realized / "summary.json")
    assert summary["rounds"][0]["trial_environment_steps"] > 0
    with pytest.raises(subprocess.CalledProcessError):
        _run(
            "scene-options", "--regions", data / "r", "--out", tmp_path / "unrealized",
            "--trained", realized, "--abstract", *PURSUIT, *VALUES, "--data-dir",
            data, *COMMON, *ABSTRACT_ARMS,
        )  # fmt: skip


@pytest.mark.slow
def test_a_realizer_runs_with_the_abstract_world_model_alone(
    abstract_regions, abstract_options, realizer, tmp_path
):
    data, fresh = abstract_regions, tmp_path / "realized-fresh"
    _run(
        "scene-options", "--regions", data / "r", "--out", fresh, "--abstract",
        "--abstract-from", abstract_options, "--realize", "--realize-from", realizer,
        "--online-rounds", 1, "--online-episodes", 1, "--online-updates", 2,
        *VALUES, "--data-dir", data, *COMMON, *ABSTRACT_ARMS,
    )  # fmt: skip
    manifest = _read(fresh / "manifest.json")
    assert manifest["abstraction"]["run"] == str(abstract_options)
    assert manifest["abstraction"]["path"] is not None
