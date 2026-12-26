"""Selection and outcome accounting on a frozen pool."""

import numpy as np
import pytest

pytest.importorskip("torch")

from worth_reaching.evaluation.ranking import _measure, _pool  # noqa: E402
from worth_reaching.models.trajectory_jepa import TrajectoryJEPA  # noqa: E402


def test_paired_trials_never_select_their_own_winner():
    # Direct, the critic's pick, the screening winner and two ineligible controls.
    pool = dict(
        n=3,
        scores=[0.2, 0.7, 0.2, 0.99, 1],
        anchor=1,
        task=1,
        seed=7,
        screen=[41],
        trials=[42, 43],
        tie_seed=55,
    )
    records = [
        dict(screen=[dict(success=s)], trials=[dict(success=a), dict(success=b)])
        for s, a, b in [(0, 1, 0), (0, 0, 0), (1, 0, 0), (1, 1, 1), (1, 1, 1)]
    ]
    row = _measure(pool, records)
    assert (row["top"], row["selected"]) == (1, 2)
    m = row["effects"]
    assert m["top_vs_direct"] == m["selected_vs_direct"] == -0.5
    assert m["uniform"] == pytest.approx(1 / 6)
    # One inversion and one tie on the first trial. No pairs on the second.
    assert m["pair_accuracy"] == 0.25
    records[0]["screen"][0]["success"] = 1
    assert _measure(pool, records)["selected"] == 0
    with pytest.raises(ValueError, match="overlap"):
        _measure(dict(pool, screen=[42]), records)
    records[-1]["trials"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        _measure(pool, records)


def test_route_controls_freeze_the_goal_and_use_disjoint_controller_streams():
    class Identity:
        def encode_observations(self, x):
            return x

    model = TrajectoryJEPA(np.zeros(3), np.ones(3), 1, width=16, depth=1).eval()
    pool = _pool(model, Identity(), np.zeros(3), np.ones(3), 1, 43001, 7, 1, 2, 3)
    routes = pool["targets"]
    assert len(set(pool["trials"] + pool["screen"])) == 5
    assert len(routes[0]) == 1 and all(r[-1] == [1, 1, 1] for r in routes)
    anchor = routes[pool["anchor"]]
    assert len(anchor) == len(routes[-1]) >= 3
    assert routes[-2][:-1] == anchor[:-1][::-1]
    assert routes[-1] != anchor
