"""Goal-conditioned completion through the public route and training interfaces."""

import json
import os
import sys
from dataclasses import asdict
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from worth_reaching import cli  # noqa: E402
from worth_reaching.data.play import SLOTS, Play, history_rows  # noqa: E402
from worth_reaching.models.sparse_completion import (  # noqa: E402
    predict_endpoint,
    prepare_targets,
    select_changes,
)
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


def test_endpoint_is_hidden_and_selection_preserves_only_observed_changes(tmp_path):
    model, play = _model(), _play()
    rows = play.sample(128, 5, _success, 8)
    train, val = (Table(play, rows, model) for _ in range(2))
    ix = train.positive
    b = train.get(ix, completion=True)
    before = train.get(ix)
    blank = torch.zeros_like(b.valid)
    hidden_goal = b._replace(context=b.context._replace(goal=b.context.goal + 99))
    torch.testing.assert_close(
        predict_endpoint(model, b, b.valid),
        predict_endpoint(model, hidden_goal, b.valid),
    )
    torch.testing.assert_close(
        predict_endpoint(model, b, blank),
        predict_endpoint(model, b._replace(points=b.points + 10), blank),
    )
    # When no evidence already predicts the target perfectly, retain nothing.
    exact = b._replace(
        context=b.context._replace(goal=predict_endpoint(model, b, blank))
    )
    selected, control = select_changes(model, exact, torch.Generator().manual_seed(1))
    assert not selected.any() and not control.any()
    prepare_targets(
        model,
        train,
        val,
        mode="predictive",
        updates=2,
        batch_size=8,
        seed=3,
        out=tmp_path,
    )
    with np.load(tmp_path / "train-changes.npz") as saved:
        mask = torch.from_numpy(saved["predictive"])
        random = torch.from_numpy(saved["random"])
    assert not ((mask | random) & ~b.valid).any()
    assert torch.equal(mask.sum(1), random.sum(1))
    packed = train.get(ix, completion=True)
    torch.testing.assert_close(packed.points[packed.valid], b.points[mask])
    torch.testing.assert_close(train.get(ix), before)
    torch.testing.assert_close(val.get(ix, completion=True), b)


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


@pytest.mark.slow
@pytest.mark.parametrize("env", ["scene", "cube-double"])
def test_train_and_replay_without_reference_planner(tmp_path, monkeypatch, env):
    """A tiny codec-only source, real adapter and paired development reset."""
    pytest.importorskip("ogbench")
    from worth_reaching.adapters import adapter
    from worth_reaching.data.artifacts import write_json
    from worth_reaching.evaluation.abstraction import world_models_sha
    from worth_reaching.models.continuous_completion import CompletionConfig, make_codec
    from worth_reaching.models.realization import (
        RealizationConfig,
        Tracker,
        TrackerConfig,
        tracker_weights,
    )
    from worth_reaching.models.route_executor import RouteExecutor, RouteVelocity
    from worth_reaching.models.same import Same, same_net
    from worth_reaching.models.training import save_weights, weights

    task = adapter(env, data_dir=tmp_path)
    size, rows = task.observation_size, task.action_limit + 20
    torch.manual_seed(4)
    rng = np.random.default_rng(4)
    offline, route = tmp_path / "offline", tmp_path / "route"
    offline.mkdir()
    route.mkdir()
    for suffix in ("", "-val"):
        # Revisit each state so a hindsight goal can be reached before the budget.
        states = rng.normal(size=(10, size)).astype(np.float32)
        np.savez(
            tmp_path / f"{task.name}{suffix}.npz",
            observations=states[np.arange(rows) % len(states)],
            actions=np.zeros((rows, task.action_size), np.float32),
            terminals=np.arange(rows) == rows - 1,
        )
    mean, scale = np.zeros(size, np.float32), np.ones(size, np.float32)
    config = CompletionConfig(width=16, latent_size=8, representation="predictive")
    entry = dict(run=str(offline), weights="world-models.pt", abstract=asdict(config))
    codec = make_codec(config, size)
    save_weights(
        offline / entry["weights"],
        dict(abstract=dict(mean=mean, scale=scale, codec=weights(codec))),
    )
    digest = world_models_sha(entry)
    write_json(
        offline / "manifest.json",
        dict(
            environment=task.environment,
            abstraction=entry,
            train_sha256=sha256(
                (tmp_path / f"{task.name}.npz").read_bytes()
            ).hexdigest(),
            realizer=dict(run=str(offline), world_models_sha256=digest),
        ),
    )
    write_json(
        route / "manifest.json",
        dict(task=task.name, world_models_sha256=digest),
    )
    # Keep the CLI smoke on a single decision. The fast checks above train
    # on nonempty spans and exercise completion with a fixed suffix.
    net = same_net(8)
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.constant_(net[-1].bias, -1)
    Same(net).save(route / "same.pt")
    np.savez(route / "key-changes.npz", rest=[[0, 4], [0.5, 0.5], [0.5, 0.5]])
    cfg = RealizationConfig(width=16, heads=2, depth=1)
    executor = RouteExecutor(
        RouteVelocity(size, 8, cfg), (mean, scale, scale), task.action_limit
    )
    executor.save(route / "route-executor.pt", cfg, {})
    tracker = Tracker(size, task.action_size, TrackerConfig(width=16, layers=1))
    save_weights(offline / "tracker.pt", tracker_weights(tracker))

    def run(out, *args):
        argv = [
            "wr",
            "trajectory-jepa",
            "--env",
            env,
            "--source",
            str(tmp_path),
            "--data-dir",
            str(tmp_path),
            "--out",
            str(out),
            *args,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        with patch.dict(os.environ):
            cli.main()
        return json.loads((out / "summary.json").read_text())

    model, replay = tmp_path / "model", tmp_path / "replay"
    train = run(
        model,
        "--episodes",
        "1",
        "--windows",
        "64",
        "--updates",
        "2",
        "--batch-size",
        "8",
        *(["--change-targets", "random"] if env == "scene" else []),
    )
    if env == "scene":
        assert train["selection"]["train"]["windows"] > 0
    assert train["training_environment_steps"] == 0
    assert np.isfinite(train["offline"]["final"]["brier"])
    run(replay, "--reuse", str(model), "--task", "1", "--eval-repeats", "1")
    record = json.loads((replay / "task-1-43001.json").read_text())
    assert len(record["direct"]["decisions"]) == 1
    assert set(record["planned"]["decisions"][0]["lengths"]) == set(range(SLOTS + 1))
    assert all(
        1 <= record[arm]["steps"] <= task.action_limit for arm in ("direct", "planned")
    )

    if env == "cube-double":
        # Exercise training, prefix termination and replay on cheap two-step resets.
        class ShortEpisodes:
            def reset(self, task, seed):
                self.steps = 0
                return mean.copy(), scale.copy()

            def step(self, action):
                self.steps += 1
                return mean.copy(), False, self.steps == 2

            def close(self):
                pass

        monkeypatch.setattr(type(task), "episodes", lambda self: ShortEpisodes())

        def paired(out, *extra):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "wr",
                    "paired-routes",
                    "--env",
                    env,
                    "--data-dir",
                    str(tmp_path),
                    "--trained",
                    str(model),
                    "--out",
                    str(out),
                    "--train-task",
                    "1",
                    "--train-repeats",
                    "2",
                    "--updates",
                    "1",
                    "--eval-repeats",
                    "1",
                    *extra,
                ],
            )
            with patch.dict(os.environ):
                cli.main()
            return json.loads((out / "summary.json").read_text())

        correction = tmp_path / "correction"
        first = paired(correction)
        assert first["training"]["steps"] == 10
        assert first["training"]["early"] == 1
        by_group = first["development"]["by_exposure"]
        assert by_group["held_out"]["paired"]["tasks"] == 4
        assert by_group["interaction_train"]["paired"]["tasks"] == 1
        second = paired(tmp_path / "recheck", "--reuse", str(correction))
        assert second["training"]["steps"] == 0
        assert first["development"] == second["development"]
        gaps = tmp_path / "gaps"
        result = paired(gaps, "--reuse", str(correction), "--held-out-gaps")
        manifest = json.loads((gaps / "manifest.json").read_text())
        assert {t for t, _ in manifest["dev_starts"]} == {2, 3, 4, 5}
        assert result["training"]["steps"] == 0
        assert result["development"]["early"] == 4
        assert result["development"]["metrics"] == {}
        with pytest.raises(SystemExit) as rejected:
            paired(tmp_path / "overlap", "--train-offset", "19999")
        assert rejected.value.code == 2 and not (tmp_path / "overlap").exists()
