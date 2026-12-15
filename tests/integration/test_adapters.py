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


def test_the_cube_double_adapter_scores_like_the_environment(tmp_path):
    pytest.importorskip("ogbench")
    import mujoco

    from worth_reaching.adapters import adapter

    rng = np.random.default_rng(2)
    terminals = np.arange(20) % 10 == 9
    np.savez(
        tmp_path / "cube-double-play-v0.npz",
        observations=rng.normal(size=(20, 37)).astype(np.float32),
        actions=rng.uniform(-1, 1, (20, 5)).astype(np.float32),
        terminals=terminals,
    )
    cube = adapter("cube-double", data_dir=tmp_path)
    assert cube.demonstrations("train").ends.tolist() == [9, 19]
    assert (cube.observation_size, cube.action_limit) == (37, 500)
    assert cube.starts("dev", 1) == [(task, 43001) for task in range(1, 6)]

    # Cubes moved onto their goal places, or 2 or 6 cm beside the first one.
    episodes = cube.episodes()
    native = episodes.env.environment.unwrapped
    try:
        for task in (4, 5):
            start, goal = episodes.reset(task, 43001)
            assert not cube.success(start, goal)
            places = [
                native._data.mocap_pos[i].copy() for i in native._cube_target_mocap_ids
            ]
            for shift, expected in ((0.0, True), (0.02, True), (0.06, False)):
                episodes.reset(task, 43001)
                for index, place in enumerate(places):
                    joint = native._data.joint(f"object_joint_{index}").qpos
                    joint[:3] = place + [shift * (index == 0), 0, 0]
                    joint[3:] = [1, 0, 0, 0]
                mujoco.mj_forward(native._model, native._data)
                observation, success, _ = episodes.step(np.zeros(5, np.float32))
                assert success == expected == bool(cube.success(observation, goal))
    finally:
        episodes.close()
