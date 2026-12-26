"""Goal-conditioned completion through the public route and training interfaces."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from worth_reaching import cli  # noqa: E402
from worth_reaching.data.play import SLOTS, Play, history_rows  # noqa: E402
from worth_reaching.models.trajectory_jepa import Table, TrajectoryJEPA, fit  # noqa: E402


def _model():
    torch.manual_seed(5)
    return TrajectoryJEPA(np.zeros(3), np.ones(3), 1, width=16, depth=1).eval()


def _play():
    obs = np.arange(60, dtype=np.float32).reshape(20, 3)
    actions = np.arange(20, dtype=np.float32)[:, None]
    return Play(
        obs, actions, obs, np.array([9, 19]), [np.arange(10), np.arange(10, 20)]
    )


def _success(x, g):
    return (x == g).all(-1)


def test_public_history_includes_start_and_never_the_outgoing_action():
    rows = history_rows(np.array([0, 5, 10]), np.array([0, 7, 20]))
    assert rows.tolist() == [[-1] * 4, [-1, -1, 5, 6], [10, 13, 16, 19]]
    play = _play()
    d = play.sample(256, 5, _success, 3)
    for i, t in enumerate(d["now"]):
        past = d["past"][i]
        past = past[past >= 0]
        assert (past < t).all() and (past // 10 == t // 10).all()
        future = d["middle"][i]
        future = future[future >= 0]
        assert (future > t).all() and (future // 10 == t // 10).all()
        assert d["hit"][i] == (0 < d["goal"][i] - t <= round(d["budget"][i] * 5))
    assert d["hit"].any() and not d["hit"].all()


def test_masked_targets_and_gap_length_are_private():
    model = _model()
    c = model._context([], np.zeros(3), np.ones(3), 1.0)
    x = torch.randn(1, SLOTS, 3)
    valid = torch.arange(SLOTS)[None] < 4
    hidden = valid & (torch.arange(SLOTS)[None] > 0) & (torch.arange(SLOTS)[None] < 3)
    y = x.clone()
    y[:, 1:3] = 3000
    torch.testing.assert_close(
        model.predict(c, x, valid, hidden), model.predict(c, y, valid, hidden)
    )
    y[:, 1] = x[:, 3]
    left = torch.tensor([1])
    torch.testing.assert_close(
        model.lengths(c, x, valid, hidden, left),
        model.lengths(
            c, y, torch.arange(SLOTS)[None] < 2, torch.zeros_like(hidden), left
        ),
    )


def test_completion_keeps_anchors_and_compares_whole_routes():
    model = _model()
    a, b, c, d, e, f = np.arange(18, dtype=np.float32).reshape(6, 3)
    args = ([(a, np.ones(1))], b, f, 0.7)
    plan = model.plan(*args, prefix=(c,), suffix=(d, e), seed=17, steps=2)
    assert len(plan.routes) == 1 + 2 * (SLOTS - 3)
    for route in plan.routes:
        assert route.goal is f and route.intermediates[0] is c
        assert route.intermediates[-2] is d and route.intermediates[-1] is e
    scores = model.score(*args, [r.intermediates for r in plan.routes])
    np.testing.assert_allclose(plan.scores, scores, atol=1e-6)
    assert plan.best is plan.routes[scores.argmax()]
    assert len(model.plan(*args, seed=3, steps=2).routes[0].intermediates) == 0
    assert len(model.plan(*args, seed=3, suffix=(a,) * SLOTS).routes) == 1
    with pytest.raises(ValueError):
        model.plan(*args, seed=3, suffix=(a,) * (SLOTS + 1))
    second = model.plan(*args, prefix=(c,), suffix=(e, d), seed=17, steps=2)
    assert not np.allclose(
        plan.routes[1].intermediates[1], second.routes[1].intermediates[1]
    )
    changed = model.score([(e, np.zeros(1))], b, f, 0.7, [(), (c, d, e)])
    assert not np.allclose(changed, model.score(*args, [(), (c, d, e)]))


def test_guidance_leaves_critic_identical_and_round_trips(tmp_path):
    play = _play()
    models = []
    for guided in (True, False):
        model = _model()
        table = Table(play, play.sample(128, 5, _success, 8), model)
        report = fit(
            model, table, table, updates=4, batch_size=16, seed=5, guided=guided
        )
        assert np.isfinite(report["final"]["brier"])
        models.append(model)
    for k, v in models[0].critic.state_dict().items():
        torch.testing.assert_close(v, models[1].critic.state_dict()[k], rtol=0, atol=0)
    assert not torch.equal(models[0].length.weight, models[1].length.weight)
    path = tmp_path / "trajectory.pt"
    model.save(path)
    other = TrajectoryJEPA.load(path)
    args = ([], play.z[0], play.z[1], 0.5)
    np.testing.assert_array_equal(
        model.plan(*args, seed=7).scores, other.plan(*args, seed=7).scores
    )


def test_public_training_command(tmp_path, monkeypatch):
    from worth_reaching import adapters
    from worth_reaching.evaluation import trajectory_jepa as runner

    play = _play()
    data = SimpleNamespace(
        actions=play.actions, observations=play.z, ends=play.ends, fingerprint="data"
    )
    task = SimpleNamespace(
        environment="fixture",
        action_limit=5,
        action_size=1,
        success=_success,
        demonstrations=lambda split: data,
        first_seed=lambda split: {"train": 20, "dev": 0}[split],
    )
    encoder = SimpleNamespace(encode_observations=lambda x: x)
    same = SimpleNamespace(settled=lambda x: list(range(len(x))))
    monkeypatch.setattr(adapters, "adapter", lambda name, **kwargs: task)
    monkeypatch.setattr(
        runner,
        "_assets",
        lambda *args: ({"train_sha256": "data"}, "hash", encoder, same),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wr",
            "trajectory-jepa",
            "--source",
            "fixture",
            "--out",
            str(tmp_path),
            "--episodes",
            "2",
            "--windows",
            "128",
            "--updates",
            "2",
            "--batch-size",
            "8",
        ],
    )
    cli.main()
    assert (tmp_path / "trajectory.pt").exists()
    assert (
        json.loads((tmp_path / "summary.json").read_text())[
            "training_environment_steps"
        ]
        == 0
    )
