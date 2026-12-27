"""Transfer tests use only small public token encoders and synthetic episodes."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from worth_reaching.models.continuous_completion import (  # noqa: E402
    CompletionConfig,
    FrozenEncoder,
    make_codec,
)
from worth_reaching.models.trajectory_jepa import TrajectoryJEPA  # noqa: E402
from worth_reaching.models.transformer import TransformerConfig  # noqa: E402
from worth_reaching.planning.transfer import ChangeBank, segments  # noqa: E402


def test_segment_index_includes_final_row_and_never_crosses_resets():
    pts, ep, a, b = segments(np.array([4, 8]), np.array([2, 2, 4, 4, 4, 6, 8, 8, 8]), 2)
    assert list(zip(pts[a], pts[b])) == [(0, 2), (2, 4), (5, 6), (6, 8)]
    assert np.array_equal(ep[a], ep[b])


def test_transfer_preserves_recipient_tokens_and_uses_independent_donors():
    torch.manual_seed(8)
    cfg = CompletionConfig(
        backbone="transformer",
        tokenizer="cube-double-indexed",
        latent_size=8,
        transformer=TransformerConfig(
            width=16, depth=1, slots=2, reach_slots=1, entity_pool=True
        ),
    )
    enc = FrozenEncoder(
        cfg,
        make_codec(cfg, 37).eval(),
        np.zeros(37, np.float32),
        np.ones(37, np.float32),
    )
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 37)).astype(np.float32)
    # One change per episode. The donor backgrounds differ from the query.
    x[1] = x[0]
    x[1, 19:28] += 2
    x[3] = x[2]
    x[3, 28:] += 2
    bank = ChangeBank(enc, x[:4], np.array([1, 3]), np.array([1, 1, 3, 3]), 2, seed=8)
    reach = ChangeBank(
        enc, x[:4], np.array([1, 3]), np.array([1, 1, 3, 3]), 2, seed=8, readout="reach"
    )
    # A token from the reference itself must recover its original code in
    # that background, whichever token was substituted.
    for j, index in enumerate(bank.panel):
        decoded = torch.cat(
            [
                part.keys[index].reshape(3, len(bank.panel), -1)[:, j]
                for part in (reach, bank)
            ],
            dim=1,
        )
        expected = enc.encode_observations(x[index : index + 1])
        np.testing.assert_allclose(
            decoded.numpy(), np.repeat(expected, 3, 0), atol=2e-6
        )
    model = TrajectoryJEPA(np.zeros(8), np.ones(8), 5, width=16, depth=1).eval()
    current, goal, before, after = x[4:]
    history = [(x[0], np.zeros(5, np.float32))]
    kw = dict(prefix=(before,), suffix=(after,), seed=7)
    output = bank.propose(model, history, current, goal, 0.6, **kw)
    repeated = bank.propose(model, history, current, goal, 0.6, **kw)
    assert output.sources == repeated.sources
    pair = output.sources[2]
    assert {p[1] for p in pair} == {0, 1}
    assert {p[0] for p in pair} == {1, 2}
    state = before.copy()
    for pos, (slot, episode, src, dst) in enumerate(pair, 1):
        assert src == 2 * episode and dst == src + 1
        at = 19 + (slot - 1) * 9
        state[at : at + 9] = x[dst, at : at + 9]
        expected = enc.encode_observations(np.stack([state, x[dst]]))
        for name, z in zip(("transfer", "copy"), expected):
            np.testing.assert_allclose(
                output.plans[name].routes[2].intermediates[pos], z, atol=2e-6
            )
    z = enc.encode_observations(x)
    # An inserted point must not overwrite the transferred anchors.
    hybrid = output.plans["hybrid"].routes[2].intermediates
    assert len(hybrid) == 5
    for anchor in output.plans["transfer"].routes[2].intermediates:
        assert any(np.array_equal(anchor, a) for a in hybrid)
    for name, plan in output.plans.items():
        assert len(plan.routes) == 6
        for route in plan.routes:
            np.testing.assert_allclose(route.goal, z[5], atol=2e-6)
            np.testing.assert_allclose(route.intermediates[0], z[6], atol=2e-6)
            np.testing.assert_allclose(route.intermediates[-1], z[7], atol=2e-6)
        scores = model.score(
            [(z[0], history[0][1])],
            z[4],
            z[5],
            0.6,
            [r.intermediates for r in plan.routes],
        )
        np.testing.assert_allclose(plan.scores, scores, atol=2e-6)
        np.testing.assert_array_equal(plan.scores, repeated.plans[name].scores)
    direct = bank.propose(model, [], goal, goal, 1.0, seed=5)
    assert direct.sources == [[]]
    assert direct.plans["transfer"].best.intermediates == ()
