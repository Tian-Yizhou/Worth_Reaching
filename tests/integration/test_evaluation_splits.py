import pytest


def test_seen_starts_are_the_resets_the_values_were_fitted_on(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.evaluation.token_options import SEED_BASE, evaluation_seeds

    online = {"rounds": 3, "episodes": 8}
    archive = tmp_path / "train.npz"
    np.savez(archive, seeds=np.arange(1, 11))
    # The last online round's resets, the demonstrations' resets, the held-out ones.
    assert evaluation_seeds("train", 4, online, archive, 9) == [9017, 9018, 9019, 9020]
    assert evaluation_seeds("archive", 3, online, archive, 9) == [1, 2, 3]
    dev = SEED_BASE["dev"]
    assert evaluation_seeds("dev", 2, online, archive, 9) == [dev, dev + 1]
    with pytest.raises(ValueError):
        evaluation_seeds("train", 9, online, archive, 9)
    with pytest.raises(ValueError):
        evaluation_seeds("archive", 10, online, archive, 9)  # validation excluded

    pytest.importorskip("ogbench")
    from worth_reaching.adapters import adapter
    from worth_reaching.evaluation.scene_options import training_starts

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
