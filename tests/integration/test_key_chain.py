"""Goal-conditioned chains of key changes, the models and the planner."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from worth_reaching.data.trajectory_windows import ContinuousTrajectories  # noqa: E402


class _Near(torch.nn.Module):
    """Same while the anchor and the state are within 0.5."""

    def forward(self, x):
        return (0.5 - x[:, :1]) * 20


def _steps(lengths, values):
    return np.concatenate(
        [np.full((n, 1), v, np.float32) for n, v in zip(lengths, values)]
    )


def _success(observations, goals):
    return np.abs(np.asarray(observations) - np.asarray(goals)).max(-1) < 0.5


def _same():
    from worth_reaching.models.same import Same

    same = Same(_Near())
    same.learn_rest(
        [_steps([30 + k, 2 + k % 3, 28 + k, 3, 31], [0, 1, 2, 3, 4]) for k in range(6)]
    )
    return same


def _archive(values_per_episode, length=30):
    """Episodes of piecewise constant 1-d states, each value held about `length`
    rows."""
    episodes = [
        _steps([length + k % 3 for k in range(len(v))], v) for v in values_per_episode
    ]
    observations = np.concatenate(episodes)
    ends = np.cumsum([len(e) for e in episodes]) - 1
    return ContinuousTrajectories(
        observations, np.zeros((len(observations), 1), np.float32), ends
    )


def test_a_point_is_kept_when_it_raises_the_reach_probability():
    from worth_reaching.models.key_chain import raises

    later = np.array([[0.1, 0.3, 0.25, 0.5, -np.inf]])
    assert raises(np.array([0.2]), later).tolist() == [
        [False, True, False, True, False]
    ]


def _closeness(x):
    """A stand-in for P(s, g): higher the closer the state is to the goal."""
    return lambda s, g: 1 - np.abs(x[s] - x[g]) / 10


def test_chains_keep_the_key_points_that_raise_the_reach_probability():
    from worth_reaching.models.key_chain import (
        CHAIN,
        Chains,
        completion_rows,
        value_rows,
    )

    data = _archive([[0, 1, 2, 1, 3], [5, 6, 7]])
    chains = Chains.build(data, data.observations, _same(), _success)
    x = data.observations[:, 0]
    # The last row is a key point too, here alike the last state that rests.
    assert [x[p].tolist() for p in chains.points] == [[0, 1, 2, 1, 3, 3], [5, 6, 7, 7]]
    # Key points the success test cannot tell apart, itself included.
    one = chains.points[0][1]
    assert x[chains.matching(one)].tolist() == [1, 1]
    last = chains.points[0][-1]
    first = chains.reached(0, int(chains.begins[0]), last, 1000)
    assert x[first] == 3 and first == chains.points[0][-2]
    assert chains.reached(0, int(chains.begins[0]), last, 10) == -1

    reach = _closeness(x)
    o = chains.observed(300, 0, reach, limit=1000)
    assert o["chain"].shape == (300, CHAIN)
    assert (o["end"] >= 0).any() and (o["end"] < 0).any()
    for now, chain, goal, end in zip(o["now"], o["chain"], o["goal"], o["end"]):
        points = chain[chain >= 0]
        e = int(np.searchsorted(data.ends, now))
        assert (np.searchsorted(data.ends, points) == e).all()
        assert (points > now).all() and (np.diff(points) > 0).all()
        if end >= 0:
            assert (points < end).all() and x[end] == x[goal]
        # Every point raises the probability of reaching the goal.
        p = reach(np.r_[now, points], np.full(len(points) + 1, goal))
        assert (np.diff(p) > 0).all()
    # The demonstration 0 -> 1 -> 2 -> 1 -> 3, toward 3: the return to 1 is dropped.
    start = int(chains.begins[0])
    picked = (o["now"] == start) & (x[o["goal"]] == 3) & (o["end"] >= 0)
    if picked.any():
        chain = o["chain"][np.flatnonzero(picked)[0]]
        assert x[chain[chain >= 0]].tolist() == [1, 2]

    c = completion_rows(o)
    assert (c["chain"][np.arange(len(c["now"])), c["length"] - 1] >= 0).all()
    for chain, n in zip(c["chain"], c["length"]):
        assert (chain[n - 1 :] == chain[n - 1]).all()
    v = value_rows(o, 0, 1000)
    assert not v["label"][o["end"] < 0].any()
    assert (v["label"] == ((o["end"] >= 0) & (o["took"] <= v["budget"]))).all()


def test_value_budgets_carry_no_hint_of_the_label():
    from worth_reaching.models.key_chain import value_rows

    # Half the samples reach the goal late in the limit, half never do: the budget
    # must be drawn the same way for both, so budget = limit is no sign of success.
    n, limit = 20_000, 100
    samples = {"end": np.where(np.arange(n) % 2 == 0, 5, -1), "took": np.full(n, 90)}
    v = value_rows(samples, 0, limit)
    hit = samples["end"] >= 0
    assert v["budget"].min() >= 1 and v["budget"].max() <= limit
    assert abs(v["budget"][hit].mean() - v["budget"][~hit].mean()) < 2
    top = v["budget"] >= limit - 4
    assert abs(hit[top].mean() - 0.5) < 0.1


def test_chains_join_demonstrations_at_alike_key_points():
    from worth_reaching.models.key_chain import Chains

    # Both demonstrations pass a state worth 2; the first one stops there.
    data = _archive([[0, 1, 2], [5, 2, 7, 8]])
    chains = Chains.build(data, data.observations, _same(), _success)
    x = data.observations[:, 0]
    w = chains.joined(50, 0, _closeness(x), limit=1000)
    assert len(w["now"]) > 0
    for row in zip(w["chain"], w["head"], w["joint"], w["rest"], w["end"]):
        chain, head, joint, rest, end = row
        k1, k2 = int((head >= 0).sum()), int((rest >= 0).sum())
        assert x[joint] == 2.0 and chain[k1] == joint
        np.testing.assert_array_equal(chain[k1 + 1 : k1 + 1 + k2], rest[:k2])
        # The rest goes on along the other demonstration.
        assert np.searchsorted(data.ends, end) == 1
        assert (np.searchsorted(data.ends, rest[:k2]) == 1).all()


def _tiny():
    from worth_reaching.models.key_chain import ChainConfig

    return ChainConfig(
        width=32,
        heads=2,
        depth=1,
        batch_size=16,
        reach_updates=10,
        completion_updates=10,
        value_updates=10,
        improve_updates=4,
        improve_candidates=3,
        samples=200,
    )


def test_the_models_train_propose_score_and_reload(tmp_path):
    from worth_reaching.models.key_chain import (
        CHAIN,
        Chains,
        KeyChainModels,
        fit_key_chains,
    )

    data = _archive([[0, 1, 2, 1, 3], [5, 6, 7], [0, 2, 4]])
    latents = np.concatenate((data.observations, -data.observations), 1)
    chains = Chains.build(data, latents, _same_on_first(), _success)
    models = fit_key_chains(chains, latents, 200, _tiny(), seed=0)
    p = models.reach_probability(latents[:3], latents[-3:])
    assert p.shape == (3,) and ((p >= 0) & (p <= 1)).all()
    past, current, goal = [latents[0]], latents[40], latents[-1]
    proposed = models.propose(past, current, goal, 5, seed=1, given={2: latents[70]})
    assert proposed.shape == (5, CHAIN, 2)
    np.testing.assert_allclose(proposed[:, 2], np.repeat(latents[70][None], 5, 0))
    values = models.score(past, current, goal, [[], list(proposed[0, :3])], 0.5)
    assert values.shape == (2,) and ((values >= 0) & (values <= 1)).all()
    models.save(tmp_path / "chains.pt")
    again = KeyChainModels.load(tmp_path / "chains.pt")
    np.testing.assert_allclose(
        again.score(past, current, goal, [[], list(proposed[0, :3])], 0.5), values
    )


def _same_on_first():
    from worth_reaching.models.same import Same

    class Net(torch.nn.Module):
        def forward(self, x):  # |a - s| of the first coordinate
            return (0.5 - x[:, :1]) * 20

    same = Same(Net())
    same.rest = _same().rest
    return same


def test_route_segments_follow_the_key_changes():
    from worth_reaching.models.contribution import next_changes
    from worth_reaching.models.route_executor import POINTS, chain_segments

    data = _archive([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]] * 3)
    changes = next_changes(_same(), data.observations, data.ends)
    now, end, rows, present = chain_segments(
        data, 64, np.random.default_rng(0), changes
    )
    for n, e, r, p in zip(now, end, rows, present):
        points = r[p]
        assert points[0] == changes[n] and points[-1] == e
        assert all(changes[a] == b for a, b in zip(points[:-1], points[1:]))
        assert 1 <= p.sum() <= POINTS and p[-1]


class _Route:
    region_size = 2

    def plans(self, state, route, seed, samples=1):
        return np.repeat(state[None, None], 16, 1), np.arange(1, 17)[None] * 8


class _Tracker:
    def act(self, state, keyframe, gap):
        return np.zeros(2, np.float32)


def test_the_planner_decides_at_the_start_and_when_a_point_is_reached():
    from worth_reaching.models.key_chain import Chains, fit_key_chains
    from worth_reaching.planning.key_chain import KeyChainPlanner

    data = _archive([[0, 1, 2, 3], [0, 2, 3]])
    latents = np.concatenate((data.observations, data.observations), 1)
    same = _same_on_first()
    chains = Chains.build(data, latents, same, _success)
    models = fit_key_chains(chains, latents, 200, _tiny(), seed=0)
    planner = KeyChainPlanner(
        models,
        lambda observation: np.array([observation[0]] * 2, np.float32),
        same,
        _Route(),
        _Tracker(),
        key=0,
        limit=100,
        samples=4,
    )
    goal = np.array([3.0], np.float32)
    action = planner(np.array([0.0], np.float32), goal)
    assert action.shape == (2,) and planner.log.triggers == {"start": 1}
    chain = planner.chain
    assert np.allclose(chain[-1], [3, 3])
    if len(chain) > 1:
        planner(np.asarray(chain[0][:1], np.float32), goal)
        assert planner.log.triggers.get("reached") == 1
