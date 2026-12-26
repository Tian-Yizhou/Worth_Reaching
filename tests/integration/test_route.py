"""The same route can be consumed by the baseline and paired deletion arms."""

import numpy as np
import pytest

from worth_reaching.planning.route import Route


def test_deleting_a_span_preserves_order_goal_and_source():
    a, b, goal = (np.array([i]) for i in range(3))
    route = Route(goal, (a, b, a))
    shorter = route.without(1, 3)
    assert shorter.targets[0] is a
    assert shorter.targets[1] is goal
    assert len(route.targets) == 4
    assert route.without(0, 1).targets[0] is b
    assert route.without(0, 3).targets == (goal,)
    assert Route(goal).targets == (goal,)


@pytest.mark.parametrize("start, stop", [(-1, 1), (0, 0), (1, 0), (0, 2)])
def test_cannot_delete_the_goal_or_an_invalid_span(start, stop):
    with pytest.raises(IndexError):
        Route("goal", ("point",)).without(start, stop)


def test_cannot_change_the_route_by_mutating_a_list():
    with pytest.raises(TypeError):
        Route("goal", ["point"])
