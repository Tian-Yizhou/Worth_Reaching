"""Tasks behind the adapter interface."""

import numpy as np
import pytest


def _scene_archive(path, seed):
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


def test_the_scene_adapter_wraps_the_scene_code(tmp_path):
    pytest.importorskip("ogbench")
    from worth_reaching.adapters import adapter
    from worth_reaching.evaluation.scene_reachability import scene_success
    from worth_reaching.tasks.ogbench_manipulation.scene import Scene

    _scene_archive(tmp_path / "scene-play-v0.npz", 1)
    scene = adapter("scene", data_dir=tmp_path)
    data = scene.demonstrations("train")
    assert data.observations.shape == (30, 40) and data.ends.tolist() == [14, 29]
    observations, goals = data.observations, data.observations[::-1]
    np.testing.assert_array_equal(
        scene.success(observations, goals), scene_success(observations, goals)
    )
    assert scene.success(observations, observations).all()
    assert scene.starts("test", 2)[:3] == [(1, 83001), (1, 83002), (2, 83001)]
    assert (scene.action_limit, scene.tasks) == (750, (1, 2, 3, 4, 5))

    episodes, native = scene.episodes(), Scene()
    try:
        observation, goal = episodes.reset(2, 43001)
        start = native.capture(2, 43001)
        np.testing.assert_array_equal(observation, start.observation)
        np.testing.assert_array_equal(goal, start.goal)
        action = np.full(5, 0.2, dtype=np.float32)
        after, success, done = episodes.step(action)
        np.testing.assert_array_equal(after, native.step(action)[0])
        assert (success, done) == (False, False)
    finally:
        episodes.close()
        native.close()
    with pytest.raises(ValueError, match="No adapter"):
        adapter("unknown")
