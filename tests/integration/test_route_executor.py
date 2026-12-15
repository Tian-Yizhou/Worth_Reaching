"""The route executor and what weights its training: the Same network, key changes
and contribution."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from worth_reaching.data.trajectory_windows import ContinuousTrajectories  # noqa: E402
from worth_reaching.models.realization import RealizationConfig  # noqa: E402


def _steps(lengths, values):
    """One trajectory of piecewise constant 1-d latents."""
    return np.concatenate(
        [np.full((n, 1), v, np.float32) for n, v in zip(lengths, values)]
    )


class _Near(torch.nn.Module):
    """Same while the anchor and the state are within 0.5."""

    def forward(self, x):
        return (0.5 - x[:, :1]) * 20


def test_key_changes_are_the_states_that_rest():
    from worth_reaching.models.contribution import next_changes
    from worth_reaching.models.same import Same

    same = Same(_Near())
    one = _steps([30, 3, 30, 3, 31], [0, 1, 2, 3, 4])
    assert same.cuts(one) == [30, 33, 63, 66]
    trajectories = [
        _steps([30 + k, 2 + k % 3, 28 + k, 3, 31], [0, 1, 2, 3, 4]) for k in range(6)
    ]
    same.learn_rest(trajectories)
    assert same.resting(30) and not same.resting(3)
    assert same.settled(one) == [33, 66]

    latents = np.concatenate((one, one + 10))
    ends = np.array([len(one) - 1, 2 * len(one) - 1])
    changes = next_changes(same, latents, ends)
    assert changes[0] == changes[32] == 33 and changes[33] == changes[65] == 66
    assert changes[66] == changes[96] == 96  # its episode's last row
    assert changes[97] == 97 + 33 and changes[-1] == ends[-1]


def _walks(episodes=24, length=40, seed=0):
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


def test_the_same_network_learns_the_success_test():
    from worth_reaching.models.same import fit_same, same_pairs

    data = _walks()

    def success(observations, goals):
        return np.abs(observations - goals).max(-1) < 0.2

    toy = SimpleNamespace(demonstrations=lambda split: data, success=success)
    x, label = same_pairs(data.observations, data, success, 4000, 0)
    assert x.shape == (4000, 4)
    np.testing.assert_array_equal(label.numpy() > 0.5, x[:, :2].amax(1).numpy() < 0.2)
    abstract = SimpleNamespace(
        config=SimpleNamespace(latent_size=2),
        encode_observations=lambda observations: observations,
    )
    same = fit_same(abstract, toy, 0, updates=300, pairs=4000)
    states = data.observations[:200]
    assert same(states, states).mean() > 0.9
    assert same(states, states + 1).mean() < 0.1


class _Executor:
    """A GCIVL value of a 1-d walk: `-(1 - γ^n) / (1 - γ)` for `n` = 10 |s - g|."""

    config = SimpleNamespace(discount=0.99)

    def normalize(self, goals):
        return goals

    def to(self, device):
        return self

    def value(self, states, goals):
        n = 10 * (states - goals).abs()[:, 0]
        value = -(1 - 0.99**n) / (1 - 0.99)
        return value, value


def test_contribution_is_the_fall_of_the_actions_needed_per_action():
    from worth_reaching.models.contribution import Contribution

    observations = np.array([[0.0], [0.1], [0.1], [0.5], [1.0]], np.float32)
    full = SimpleNamespace(encode_observations=lambda observations: observations)
    next_change = np.array([2, 2, 3, 4, 4])
    score = Contribution(full, _Executor(), observations, next_change)
    # Row 0 toward row 4: 10 actions needed at 0.0, 9 at the next change (row 2, at
    # 0.1), over 2 actions. Row 2 toward row 4: 9, then 5 at row 3. Row 0 toward
    # row 1: the end comes before the next change.
    got = score(np.array([0, 2, 0]), np.array([4, 4, 1]))
    np.testing.assert_allclose(got, [(10 - 9) / 2, (9 - 5) / 1, (1 - 0) / 1], rtol=1e-3)


def _config():
    return RealizationConfig(
        keyframes=16, min_span=16, max_span=128, width=32, depth=1, heads=2,
        updates=4, batch_size=16, flow_steps=4,
    )  # fmt: skip


def test_route_batches_hide_absent_points_and_keep_the_better_neighbour():
    from worth_reaching.models.route_executor import (
        POINTS,
        RouteBatches,
        segments,
    )

    data = _walks()
    regions = np.round(data.observations * 2) / 2
    norms = (np.zeros(2), np.ones(2), np.ones(2))
    plain = RouteBatches(data, regions, *norms, size=16, seed=0, longest=40)
    noisy, time, condition, velocity = plain(0)
    assert noisy.shape == velocity.shape == (16, 16 * 2) and time.shape == (16, 1)
    slots = condition[:, -POINTS:].numpy()
    points = condition[:, 2 + 16 : -POINTS].numpy().reshape(16, POINTS, 2)
    assert (points[slots < 0] == 0).all() and (slots[:, -1] == 1).all()

    def later(now, end):  # prefer the current state further along
        return now.astype(float)

    weighted = RouteBatches(
        data, regions, *norms, size=16, seed=0, longest=40, contribution=later
    )
    rng = np.random.default_rng(3)
    now, end, _, _ = segments(data, 32, rng, 40)
    pairs = np.argsort(end - now, kind="stable").reshape(-1, 2)
    kept = weighted._draw(np.random.default_rng(3))[0]
    np.testing.assert_array_equal(kept, now[pairs].max(1))


def test_the_route_executor_is_trained_saved_and_followed(tmp_path):
    from worth_reaching.models.route_executor import RouteExecutor, fit_route_executor
    from worth_reaching.planning.realization import RouteFollower

    data = _walks()
    regions = np.round(data.observations * 2) / 2
    norms = (np.zeros(2, np.float32), np.ones(2, np.float32), np.ones(2, np.float32))
    model = fit_route_executor(
        data, regions, norms, seed=0, longest=40, out=tmp_path / "ck", config=_config()
    )
    route = [regions[5], regions[20]]
    keys, offsets = model.plans(data.observations[0], route, seed=1, samples=2)
    assert keys.shape == (2, 16, 2) and offsets[0, -1] == 128
    model.save(tmp_path / "route.pt", _config(), {})
    again = RouteExecutor.load(tmp_path / "route.pt")
    same, _ = again.plans(data.observations[0], route, seed=1, samples=2)
    np.testing.assert_allclose(same, keys, rtol=1e-5, atol=1e-6)
    assert again.longest == 40

    calls = []
    tracker = SimpleNamespace(act=lambda s, k, gap: calls.append(gap) or np.zeros(2))
    follow = RouteFollower(again, tracker, route, seed=1, replan=16)
    for _ in range(20):
        follow(data.observations[0])
    # Keyframes 8 actions apart, generated anew after 16 actions.
    assert calls[:9] == [8, 7, 6, 5, 4, 3, 2, 1, 8] and calls[16] == 8


def test_route_arms_need_a_route_executor_and_share_the_planner_stream():
    from worth_reaching.evaluation.options import (
        OptionRunConfig,
        option_arms,
        select_arms,
        stream_index,
    )
    from worth_reaching.models.option_value import OptionValueConfig
    from worth_reaching.planning.options import OptionPlanner

    arms = option_arms(
        OptionRunConfig(value=OptionValueConfig(goal_head=True)), (), floor=True
    )
    route = "offline/fast_floor_route@0.001"
    assert list(arms)[-1] == route and route not in select_arms(arms, None)
    assert stream_index(arms, route) == list(arms).index("offline/fast_floor@0.001")
    assert all(stream_index(arms, n) == i for i, n in enumerate(arms) if n != route)

    _, setting = arms[route]
    completion = SimpleNamespace(config=SimpleNamespace(history=4))
    follower = SimpleNamespace(route=None)
    with pytest.raises(ValueError, match="route executor"):
        OptionPlanner(
            completion, None, None, 0, 10, setting, action_size=2, follower=follower
        )
