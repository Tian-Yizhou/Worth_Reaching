import pytest


def test_interpolated_pairs_span_prediction_to_encoding():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.models.region import interpolated_pairs

    predicted = np.zeros((3, 2), dtype=np.float32)
    encoded = np.ones((3, 2), dtype=np.float32)
    states = np.arange(6, dtype=np.float32).reshape(3, 2)
    latents, realized = interpolated_pairs(predicted, encoded, states, 4, seed=1)
    assert latents.shape == (12, 2) and realized.shape == (12, 2)
    np.testing.assert_array_equal(realized[3:6], states)
    # Each latent lies on the segment from the prediction to the encoding.
    assert np.all((latents >= 0) & (latents <= 1))
    np.testing.assert_allclose(latents[:, 0], latents[:, 1])


def test_arrival_rules_follow_encoding_distance_and_region_support():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.planning.arrival import (
        EncoderConsistency,
        GaussianSupport,
        LatentGoal,
        RegionSupport,
    )

    near, far = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    goal = LatentGoal(
        np.array([0.1, 0.0]),
        samples=np.array([[0.0, 0.0], [0.0, 0.05], [2.0, 2.0]]),
    )
    consistency = EncoderConsistency(lambda observation: observation, epsilon=0.2)
    assert consistency(near, goal) and not consistency(far, goal)
    # Supports are log densities, so thresholds are logs of the old linear values.
    support = RegionSupport(bandwidth=0.1, threshold=np.log(0.5))
    assert support(near, goal) and not support(far, goal)
    assert not RegionSupport(bandwidth=0.1, threshold=np.log(0.9))(near, goal)
    tight = LatentGoal(np.zeros(2), samples=np.array([[0.0, 0.0], [0.0, 0.1]]))
    gaussian = GaussianSupport(floor=0.1, threshold=np.log(0.5))
    assert gaussian(near, tight) and not gaussian(far, tight)
    with pytest.raises(ValueError, match="decoder samples"):
        support(near, LatentGoal(np.zeros(2)))


def test_closed_loop_record_ignores_plans_after_success():
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from worth_reaching.evaluation.closed_loop import Episode, record

    plans = [
        {"step": step, "targets": [], "checks": [{"progress": step < 5}]}
        for step in (0, 4, 8, 9)
    ]
    policy = SimpleNamespace(goals=None, plans=plans)
    row = record(Episode("oracle", "forecast", 0), policy, True, 10, 6)
    assert row["targets"] == 2 and row["checks"] == {"progress": 2}
    row = record(Episode("oracle", "forecast", 0), policy, False, 10, None)
    assert row["targets"] == 4 and row["checks"] == {"progress": 2}
