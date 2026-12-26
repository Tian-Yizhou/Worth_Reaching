"""First-decision evaluation through the CLI and matched replay boundary."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from worth_reaching import cli  # noqa: E402
from worth_reaching.evaluation import deletion  # noqa: E402


class Episodes:
    def reset(self, task, seed):
        self.t = 0
        return np.array([0.0]), np.array([9.0])

    def step(self, action):
        self.t += 1
        return np.array([self.t]), self.t == 3, self.t == 3

    def close(self):
        pass


class Models:
    def propose(self, history, state, goal, samples, seed):
        assert goal.tolist() == [9.0] and np.array_equal(history[-1], state)
        if len(history) > 1:
            return np.array([[[9.0]]])
        return np.array([[[1.0], [2.0], [3.0], [9.0]]])

    def score(self, history, state, goal, candidates, budget):
        return np.ones(len(candidates))

    def reach_probability(self, states, goals):
        return states[:, 0] / 10


class Same:
    def __call__(self, a, b):
        return (a == b).all(1)

    def resting(self, duration):
        return False


class Executor:
    def plans(self, state, route, seed):
        # This controller ignores all intermediate points.
        assert route[-1].tolist() == [9.0]
        return np.array([[route[-1]]]), np.array([[5]])


def test_cli_replays_all_spans_and_keeps_last_action_success(tmp_path, monkeypatch):
    class Adapter:
        action_limit = 3

        def episodes(self):
            return Episodes()

        def starts(self, split, repeats):
            assert split == "dev"
            return [(1, seed) for seed in range(repeats)]

        def first_seed(self, split):
            return {"train": 20, "dev": 0}[split]

    import worth_reaching.adapters as adapters

    monkeypatch.setattr(adapters, "adapter", lambda name: Adapter())
    encoder = SimpleNamespace(
        config=SimpleNamespace(seed=7), encode_observations=lambda x: x
    )
    tracker = SimpleNamespace(act=lambda s, k, g: k)
    bundle = (encoder, Models(), Same(), Executor(), tracker)
    monkeypatch.setattr(
        deletion,
        "_load",
        lambda source, adapter: (bundle, dict(samples=1, replan=16), {}),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wr",
            "route-deletion",
            "--source",
            "fixture",
            "--out",
            str(tmp_path),
            "--task",
            "1",
            "--all-spans",
            "--eval-repeats",
            "2",
        ],
    )
    cli.main()
    row = json.loads((tmp_path / "task-1-0.json").read_text())
    assert len(row["arms"]) == 8
    assert row["spans"]["drop-1-3"] == [1, 3]
    assert len({arm["trace"] for arm in row["arms"].values()}) == 1
    assert all(arm["first_success"] == 3 for arm in row["arms"].values())
    assert row["arms"]["direct"]["decisions"][0]["direct"]
    assert row["arms"]["full"]["switches"] == 1
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["replays_verified"] == 2
    assert summary["steps"] == 48
    assert summary["metrics"]["full_minus_direct"]["ci95"] == [0.0, 0.0]


def test_mismatched_reset_is_rejected_before_acting():
    with pytest.raises(ValueError, match="reset"):
        deletion._rollout(Episodes(), 1, 42, np.array([0.0]), np.array([8.0]), None, 3)


def test_ranking_is_paired_per_start_and_ties_are_averaged():
    row = dict(
        task=1,
        n=2,
        reach_gain=[0.5, 0.5],
        value_loss=[1, 0],
        arms={
            k: dict(success=v, steps=1, termination="done", trace="same")
            for k, v in zip(
                ["full", "replay", "direct", "drop-0-1", "drop-1-2"], [1, 1, 0, 0, 1]
            )
        },
    )
    s = deletion.summarize([row])
    m = s["metrics"]
    assert m["full_minus_direct"]["mean"] == 1
    assert m["reach_gain_vs_uniform"]["mean"] == 0
    assert m["value_loss_vs_uniform"]["mean"] == 0.5
    assert m["last_vs_uniform"]["mean"] == -0.5
    assert m["uniform_loss"]["ci95"] is None


def test_empty_and_singleton_have_no_ranking_and_do_not_duplicate_direct():
    for n in (0, 1):
        assert list(deletion._spans(n, True)) == []
        s = deletion._effects(
            dict(n=n, arms={"full": {"success": 1}, "direct": {"success": 0}})
        )
        assert ("uniform_loss" in s) == bool(n)
        assert "ranking_uniform_loss" not in s


def test_wrong_replay_cannot_be_reported_as_verified():
    full = dict(success=True, steps=1, termination="success", trace="original")
    row = dict(
        task=1, seed=2, n=0, arms={"full": full, "replay": dict(full, trace="changed")}
    )
    with pytest.raises(ValueError, match="diverged"):
        deletion.summarize([row])


def test_capacity_is_checked_before_execution(tmp_path):
    from worth_reaching.planning.route import Route

    goal = np.array([9.0])
    route = Route(goal, tuple(np.array([i]) for i in range(deletion.POINTS)))
    planner = SimpleNamespace(
        propose_first=lambda x, g: route, log=SimpleNamespace(decisions=[{}])
    )
    row = deletion._pair(Episodes(), 1, 0, lambda _: planner, 3, 123, tmp_path, False)
    assert row["excluded"] == "executor_capacity" and row["arms"] == {}
    assert deletion.summarize([row])["replays_verified"] == 0
