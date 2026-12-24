"""Realize a region as a state trajectory and follow it with the tracker."""

import numpy as np
import pytest

from worth_reaching.data.trajectory_windows import ContinuousTrajectories
from worth_reaching.models.realization import (
    Realization,
    RealizationConfig,
    TrackerConfig,
    fit_realization,
    fit_tracker,
    offsets,
    tracker_from_weights,
    tracker_weights,
)
from worth_reaching.planning.realization import RealizationFollower


def walks(episodes: int = 64, length: int = 40, seed: int = 0):
    """A point moved by its action, clipped to [-1, 1] per step of 0.1."""
    rng = np.random.default_rng(seed)
    actions = rng.uniform(-1, 1, (episodes, length, 2)).astype(np.float32)
    steps = np.concatenate((np.zeros((episodes, 1, 2)), 0.1 * actions[:, :-1]), 1)
    positions = np.cumsum(steps, 1).astype(np.float32)
    return ContinuousTrajectories(
        positions.reshape(-1, 2),
        actions.reshape(-1, 2),
        np.arange(length - 1, episodes * length, length),
    )


def test_offsets_end_at_the_span():
    steps = offsets(np.array([16, 37]), 4)
    assert steps.tolist() == [[4, 8, 12, 16], [9, 18, 28, 37]]


def test_a_region_is_realized_and_followed(tmp_path):
    archive = walks()
    config = RealizationConfig(
        keyframes=4, min_span=4, max_span=16, width=32, depth=1, heads=2,
        updates=20, batch_size=32, flow_steps=4,
    )  # fmt: skip
    regions = np.round(archive.observations * 2) / 2
    model = fit_realization(archive, regions, config, seed=0, out=tmp_path / "flow")
    keyframes, steps = model.sample(
        archive.observations[0], regions[10], 10, seed=1, samples=3
    )
    assert keyframes.shape == (3, 4, 2) and steps[-1] == 10
    again = Realization.from_weights(model.weights)
    same, _ = again.sample(archive.observations[0], regions[10], 10, seed=1, samples=3)
    np.testing.assert_allclose(same, keyframes, rtol=1e-5, atol=1e-6)

    tracker = fit_tracker(
        archive,
        TrackerConfig(reach=4, width=32, layers=1, updates=20, batch_size=64),
        seed=0,
        out=tmp_path / "tracker",
    )
    tracker = tracker_from_weights(tracker_weights(tracker))
    follower = RealizationFollower(model, tracker, replan=3)
    follower.start(archive.observations[0], regions[10], 10, seed=2)
    state = archive.observations[0]
    for _ in range(10):
        action = follower.act(state)
        assert action.shape == (2,) and np.all(np.abs(action) <= 1)
        state = state + 0.1 * action
    assert follower.generations == 4 and follower.left == 0


def test_the_realization_rejects_spans_shorter_than_its_keyframes():
    with pytest.raises(ValueError):
        RealizationConfig(keyframes=8, min_span=4)
