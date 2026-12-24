import pytest


def test_training_starts_cycle_through_the_tasks_between_dev_and_test():
    pytest.importorskip("ogbench")
    from worth_reaching.adapters import adapter
    from worth_reaching.evaluation.scene_options import training_starts

    online = {"rounds": 3, "episodes": 8}
    first = adapter("scene").first_seed("train")
    begin = first + 2 * 8
    # Training resets cycle through the tasks played; each seed has one task.
    assert training_starts([2, 3, 4, 5], online, (3, 5), 2, first) == [
        (3, begin + 1),
        (3, begin + 5),
        (5, begin + 3),
        (5, begin + 7),
    ]
    with pytest.raises(ValueError):
        training_starts([2, 3, 4, 5], online, (3,), 3, first)
    # Training resets lie between the development and the test resets.
    assert (
        adapter("scene").first_seed("dev") < first < adapter("scene").first_seed("test")
    )
