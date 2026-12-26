"""Keep desired outcomes outside the dynamics and pair competing instructions."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from worth_reaching.data.play import SLOTS, Play  # noqa: E402
from worth_reaching.evaluation.unified_jepa import _effects  # noqa: E402
from worth_reaching.models.unified_jepa import UnifiedJEPA, WorldTable, fit  # noqa: E402


def _model():
    torch.manual_seed(7)
    return UnifiedJEPA(np.zeros(3), np.ones(3), np.full(7, 0.1), 1, width=16, depth=1)


def test_shared_predictor_trains_and_preserves_visible_instructions(tmp_path):
    model = _model()
    rng = np.random.default_rng(7)
    obs = rng.normal(size=(32, 4)).astype(np.float32)
    actions = obs[:, :1].copy()
    actions[[15, 31]] = np.nan
    play = Play(
        obs[:, 1:], actions, obs, np.array([15, 31]), [np.arange(16), np.arange(16, 32)]
    )
    indices = play.sample(128, 8, lambda x, y: (x == y).all(-1), 4)
    table = WorldTable(play, indices, model, SimpleNamespace(mean=0, scale=1))
    assert table.starts.tolist() == [*range(12), *range(16, 28)]
    metrics = fit(model, table, table, updates=2, batch_size=8, seed=4)
    assert np.isfinite(metrics["gap_mse"] + metrics["1"]["latent_mse"])
    b = table.get(table.gaps[:4], completion=True)
    hidden = b.valid
    p = model.complete(b.context, b.points, b.valid, hidden)
    torch.testing.assert_close(
        p, model.complete(b.context, b.points + 100, b.valid, hidden)
    )
    # Both queries must backpropagate through the same attention and readout.
    for output in (p, model.advance(table.state[:4], table.actions[:4])[:, :3]):
        model.zero_grad()
        output.square().sum().backward()
        assert model.read.weight.grad.abs().sum() > 0
        assert model.core.body.layers[0].self_attn.in_proj_weight.grad.abs().sum() > 0
    a, b, c, d, e, f = play.z[:6]
    args = ([(a, actions[0])], b, f, 0.75)
    routes = model.propose(*args, prefix=(c,), suffix=(d, e))
    assert len(routes) == SLOTS - 2
    assert routes[0].intermediates == (c, d, e)
    assert all(r.targets[-3:] == (d, e, f) for r in routes)
    model.save(tmp_path / "world.pt")
    other = UnifiedJEPA.load(tmp_path / "world.pt")
    np.testing.assert_allclose(
        routes[-1].targets, other.propose(*args, prefix=(c,), suffix=(d, e))[-1].targets
    )


def test_imagined_actions_match_frozen_follower_and_share_noise(monkeypatch):
    from worth_reaching.models.realization import (
        RealizationConfig,
        Tracker,
        TrackerConfig,
    )
    from worth_reaching.models.route_executor import RouteExecutor, RouteVelocity
    from worth_reaching.models.training import stream_seed
    from worth_reaching.planning.realization import RouteFollower
    from worth_reaching.planning.route import Route
    from worth_reaching.planning.unified_jepa import imagine

    model = _model().eval()
    obs = np.ones(4, np.float32)
    z = np.ones(3, np.float32)
    net = RouteVelocity(4, 3, RealizationConfig(width=16, depth=1, heads=2))
    torch.nn.init.normal_(net.out.weight, std=0.02)
    executor = RouteExecutor(net, (obs * 0, obs, obs), 500)
    tracker = Tracker(4, 1, TrackerConfig(width=16, layers=1)).eval()
    route = Route(z, (z * 2,))
    follower = RouteFollower(executor, tracker, route.targets, 19)
    expected = np.stack([follower(obs) for _ in range(16)])
    observed = []

    def hold(state, action):
        observed.append(action.cpu().numpy())
        return state

    monkeypatch.setattr(model, "advance", hold)
    imagine(
        model,
        SimpleNamespace(mean=obs * 0, scale=obs),
        executor,
        tracker,
        obs[None],
        z[None],
        [[route, route]],
        steps=16,
        samples=1,
        seed=stream_seed(19, 0),
    )
    np.testing.assert_allclose(
        np.stack(observed), np.repeat(expected[:, None], 2, axis=1), atol=1e-5
    )


def test_matched_evaluation_keeps_the_two_candidate_pools_separate():
    pool = dict(n=3, critic=[0, 1, 2, 5, 4], imagine=[0, 6, 1, 2, 3])
    effects = _effects(pool, np.array([0, 1, 0, 0, 1]))
    assert effects["reference_critic"] == effects["unified_critic"] == 0
    assert effects["reference_imagine"] == effects["unified_imagine"] == 1
    assert effects["imagine_same_length"] == 1
    assert effects["critic_same_length"] == 0.5
