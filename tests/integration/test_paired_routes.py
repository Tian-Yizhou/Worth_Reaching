"""A matched route edit changes only the intended gap and critic parameters."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from worth_reaching.models.paired_routes import (  # noqa: E402
    alternatives,
    fit_outcomes,
    outcome_loss,
)
from worth_reaching.models.trajectory_jepa import TrajectoryJEPA  # noqa: E402


def test_pair_loss_matches_explicit_within_start_differences_including_ties():
    p = torch.tensor([[0.1, 0.6, 0.4, 0.8], [0.8, 0.7, 0.3, 0.9]])
    y = torch.tensor([[0, 1, 1, 0], [1, 1, 1, 1]])
    e = p - y
    diffs = torch.stack([(e[:, i] - e[:, j]) ** 2 for i in range(4) for j in range(i)])
    torch.testing.assert_close(
        outcome_loss(p, y, paired=True), (e.square().mean() + diffs.mean()) / 2
    )
    torch.testing.assert_close(outcome_loss(p, y, paired=False), e.square().mean())


def test_route_learning_preserves_suffix_and_generator_and_refuses_dev(tmp_path):
    torch.manual_seed(11)
    model = TrajectoryJEPA(np.zeros(3), np.ones(3), 1, width=16, depth=1).eval()
    args = ([([0.0, 1.0, 2.0], [0.0])], np.zeros(3), np.ones(3), 0.7)
    edit = alternatives(model, *args, seed=16)
    direct, full, skip, other = edit.routes
    a, b = edit.gap
    assert 0 <= a < b < len(full.intermediates)
    assert not direct.intermediates
    assert len(edit.candidates) == 10
    np.testing.assert_array_equal(skip.targets, full.targets[:a] + full.targets[b:])
    np.testing.assert_array_equal(other.targets[:a] + other.targets[b:], skip.targets)
    row = dict(
        history=args[0],
        current=args[1],
        remaining=args[-1],
        targets=[r.targets for r in edit.routes],
        outcomes=[0, 1, 0, 1],
    )
    with pytest.raises(ValueError, match="training attempts"):
        fit_outcomes(model, [dict(row, split="dev")], paired=True, updates=1, seed=4)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    fit_outcomes(model, [dict(row, split="train")], paired=True, updates=2, seed=4)
    changed = {
        k for k, v in model.state_dict().items() if not torch.equal(v, before[k])
    }
    assert changed and all(k.startswith(("critic.", "value.")) for k in changed)
    model.save(tmp_path / "paired.pt")
    saved = TrajectoryJEPA.load(tmp_path / "paired.pt")
    replay = alternatives(saved, *args, seed=16)
    for r, s in zip(edit.candidates, replay.candidates, strict=True):
        np.testing.assert_array_equal(r.targets, s.targets)
    assert not np.array_equal(edit.original.scores, replay.original.scores)


def test_committed_suffix_cannot_be_dropped_by_choosing_the_direct_control():
    from worth_reaching.evaluation.paired_routes import _choose_gap, _gap_report

    class Critic:
        def score(self, history, current, goal, remaining, alternatives):
            assert len(history) == 1 and remaining == 0.7
            assert all(r[-1] is alternatives[1][-1] for r in alternatives[1:])
            return np.array([1.0, 0.1, 0.8, 0.3])

    args = ([([0.0, 1.0, 2.0], [0.0])], np.zeros(3), np.ones(3), 0.7)
    model = TrajectoryJEPA(np.zeros(3), np.ones(3), 1, width=16, depth=1).eval()
    batch = alternatives(model, *args, seed=7)
    decision = _choose_gap({"paired": Critic()}, *args, batch)
    assert decision["choices"]["paired"] == 2
    record = dict(task=5, outcomes=[0, 0, 1, 0], **decision)
    report = _gap_report({}, [record])
    assert report["informative"] == 1
    assert report["metrics"]["paired"]["mean"] == 1
    assert report["metrics"]["uniform"]["mean"] == pytest.approx(1 / 3)
