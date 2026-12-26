import pytest


def test_completion_conditions_on_budget_without_extending_queries():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.models.codec import ObservationCodec
    from worth_reaching.models.continuous_completion import (
        BudgetedCompletionConfig,
        public_features,
    )
    from worth_reaching.planning.receding_goals import completion_context

    config = BudgetedCompletionConfig(max_horizon=391, max_action_budget=600)
    state, goal = np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32)
    history = [(state, np.zeros(2, dtype=np.float32))]
    short, long = (
        completion_context(history, goal, budget, config) for budget in (400, 600)
    )
    np.testing.assert_array_equal(short.offsets, long.offsets)
    assert short.offsets[0, 0] == 43
    assert (short.remaining[0], long.remaining[0]) == (400, 600)
    codec = ObservationCodec(config.width, config.latent_size, state.size)
    short_features = public_features(codec, short, state, goal, config)
    long_features = public_features(codec, long, state, goal, config)
    assert short_features[0, -9].item() == pytest.approx(400 / 600)
    assert long_features[0, -9].item() == pytest.approx(1)
