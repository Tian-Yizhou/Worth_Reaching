import pytest


def _archive(np):
    """One decisive feature x (a random walk) and an irrelevant arm a, as in Scene."""
    from worth_reaching.data.trajectory_windows import ContinuousTrajectories

    rng = np.random.default_rng(0)
    episodes, length = 120, 60
    rows = []
    for _ in range(episodes):
        x = np.cumsum(rng.choice([-1, 1], length) * 0.1) + rng.normal()
        a = np.cumsum(rng.normal(0, 0.3, length)) + rng.normal()
        rows.append(np.stack([x, a, np.sin(a), np.cos(a)], axis=1))
    observations = np.concatenate(rows).astype(np.float32)
    ends = np.arange(1, episodes + 1) * length - 1
    return ContinuousTrajectories(
        observations, np.zeros((len(observations), 2), np.float32), ends
    )


def _reached(np):
    return lambda states, goals: np.abs(states[:, 0] - goals[:, 0]) < 0.15


def test_outcomes_label_whether_the_success_test_held_within_the_budget():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.models.continuous_completion import label_outcomes

    archive = _archive(np)
    reached = _reached(np)
    outcomes = label_outcomes(
        archive, reached, 400, max_budget=30, rng=np.random.default_rng(1)
    )
    assert 0.1 < outcomes.reached.mean() < 0.95
    observations, ends = archive.observations, archive.ends
    starts = [
        int(np.flatnonzero((observations == s).all(1))[0]) for s in outcomes.states
    ]
    for start, goal, budget, label in zip(
        starts, outcomes.goals, outcomes.budgets, outcomes.reached, strict=True
    ):
        end = ends[np.searchsorted(ends, start)]
        window = observations[start + 1 : min(start + int(budget), end) + 1]
        expected = bool(reached(window, np.repeat(goal[None], len(window), 0)).any())
        assert label == expected


def test_predictive_encoder_weighs_the_decisive_feature_more_than_reconstruction(
    tmp_path,
):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.models.continuous_completion import (
        LEGACY_RECIPE,
        CompletionConfig,
        fit,
        label_outcomes,
    )

    archive = _archive(np)
    mean = archive.observations.mean(0)
    scale = archive.observations.std(0) + 1e-3
    shape = dict(history=2, queries=4, max_horizon=40)
    windows = archive.sample_windows(np.random.default_rng(1), 2000, **shape)
    heldout = archive.sample_windows(np.random.default_rng(2), 32, **shape)
    rng = np.random.default_rng(5)
    states = archive.observations[rng.choice(len(archive.observations), 2000)]
    others = archive.observations[rng.choice(len(archive.observations), 2000)]
    arm, decisive = states.copy(), states.copy()
    arm[:, 1:], decisive[:, 0] = others[:, 1:], others[:, 0]
    ratios = {}
    for representation in ("reconstruction", "predictive"):
        config = CompletionConfig(
            windows=2000,
            batch_size=128,
            width=64,
            latent_size=8,
            codec_updates=800,
            predictor_updates=5,
            flow_updates=5,
            representation=representation,
            outcome_pairs=5000,
            **shape,
        )
        outcomes = (
            label_outcomes(
                archive,
                _reached(np),
                config.outcome_pairs,
                max_budget=40,
                rng=np.random.default_rng(3),
            )
            if representation == "predictive"
            else None
        )
        model = fit(
            windows,
            heldout,
            mean,
            scale,
            config,
            tmp_path / representation,
            outcomes=outcomes,
        )
        z = model.encode_observations(states)
        swap = [
            np.linalg.norm(z - model.encode_observations(changed), axis=1).mean()
            for changed in (arm, decisive)
        ]
        ratios[representation] = swap[0] / swap[1]
        assert np.isfinite(
            model.validate(heldout, compare_xy=False)["latent_prediction_mse"]
        )
    assert ratios["predictive"] < 0.75 * ratios["reconstruction"]
    with pytest.raises(ValueError, match="predictive encoder needs outcomes"):
        fit(windows, heldout, mean, scale, config, tmp_path / "missing")
    with pytest.raises(ValueError):
        CompletionConfig(representation="pixels")
    assert set(LEGACY_RECIPE) <= {
        name for name in CompletionConfig.__dataclass_fields__
    }


def test_invariance_pulls_together_states_the_success_test_cannot_tell_apart(
    tmp_path,
):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.models.continuous_completion import (
        CompletionConfig,
        fit,
        label_equivalents,
        label_outcomes,
    )

    archive = _archive(np)
    reached = _reached(np)
    first, second = label_equivalents(
        archive, reached, 20000, rng=np.random.default_rng(4)
    )
    assert len(first) > 100
    assert reached(first, second).all() and reached(second, first).all()
    assert not (first == second).all(axis=1).any()

    mean = archive.observations.mean(0)
    scale = archive.observations.std(0) + 1e-3
    shape = dict(history=2, queries=4, max_horizon=40)
    windows = archive.sample_windows(np.random.default_rng(1), 2000, **shape)
    heldout = archive.sample_windows(np.random.default_rng(2), 32, **shape)
    outcomes = label_outcomes(
        archive, reached, 5000, max_budget=40, rng=np.random.default_rng(3)
    )
    rng = np.random.default_rng(5)
    states = archive.observations[rng.choice(len(archive.observations), 2000)]
    others = archive.observations[rng.choice(len(archive.observations), 2000)]
    arm, decisive = states.copy(), states.copy()
    arm[:, 1:], decisive[:, 0] = others[:, 1:], others[:, 0]
    ratios = {}
    for weight in (0.0, 10.0):
        config = CompletionConfig(
            windows=2000,
            batch_size=128,
            width=64,
            latent_size=8,
            codec_updates=800,
            predictor_updates=5,
            flow_updates=5,
            representation="predictive",
            outcome_pairs=5000,
            invariance_weight=weight,
            **shape,
        )
        model = fit(
            windows,
            heldout,
            mean,
            scale,
            config,
            tmp_path / str(weight),
            outcomes=outcomes,
            equivalents=(first, second) if weight else None,
        )
        z = model.encode_observations(states)
        swap = [
            np.linalg.norm(z - model.encode_observations(changed), axis=1).mean()
            for changed in (arm, decisive)
        ]
        ratios[weight] = swap[0] / swap[1]
        # The outcome head is kept, and gives a probability.
        chance = model.arrival(z[:4], z[0], 1.0)
        assert ((0 <= chance) & (chance <= 1)).all() and chance[0] > 0.5
    assert ratios[10.0] < 0.75 * ratios[0.0]
    with pytest.raises(ValueError, match="invariance term needs"):
        fit(
            windows,
            heldout,
            mean,
            scale,
            config,
            tmp_path / "missing",
            outcomes=outcomes,
        )


def test_equivalent_pairs_across_episodes_cover_what_never_changes_within_one():
    np = pytest.importorskip("numpy")
    from worth_reaching.data.trajectory_windows import ContinuousTrajectories
    from worth_reaching.models.continuous_completion import label_equivalents

    # Feature 0 decides success; feature 1 is constant within an episode and ignored.
    rng = np.random.default_rng(0)
    episodes, length = 40, 25
    decisive = rng.integers(0, 3, (episodes, length)).astype(np.float32)
    ignored = np.repeat(rng.normal(size=(episodes, 1)), length, 1).astype(np.float32)
    archive = ContinuousTrajectories(
        np.stack([decisive, ignored], -1).reshape(-1, 2),
        np.zeros((episodes * length, 1), np.float32),
        np.arange(length - 1, episodes * length, length),
    )

    def reached(states, goals):
        return states[:, 0] == goals[:, 0]

    within = label_equivalents(archive, reached, 5000, rng=np.random.default_rng(1))
    assert (within[0][:, 1] == within[1][:, 1]).all()
    first, second = label_equivalents(
        archive, reached, 5000, rng=np.random.default_rng(1), across=50000
    )
    assert reached(first, second).all() and reached(second, first).all()
    differ = first[:, 1] != second[:, 1]
    # Capped at as many pairs across episodes as within them.
    assert 0 < differ.sum() <= len(within[0]) and len(first) <= 2 * len(within[0])


@pytest.mark.parametrize("entity_pool", [False, True])
def test_reach_part_and_free_part_are_trained_by_their_own_terms(entity_pool):
    """With a reach part, the outcome term trains only the reach slots' path and the
    latent prediction only the free slots' path; the trunk is trained by the free part
    (shared pooling) or by the reach part (entity pooling)."""
    torch = pytest.importorskip("torch")
    from worth_reaching.models.continuous_completion import (
        CompletionConfig,
        reach_size,
    )
    from worth_reaching.models.transformer import TokenEncoder, TransformerConfig

    transformer = TransformerConfig(
        width=16, heads=2, depth=1, slots=3, reach_slots=1, entity_pool=entity_pool
    )
    config = CompletionConfig(
        latent_size=12, backbone="transformer", tokenizer="cube-double-indexed",
        transformer=transformer,
    )  # fmt: skip
    assert reach_size(config) == 4
    encoder = TokenEncoder("cube-double-indexed", 12, transformer)
    latent = encoder(torch.randn(5, 37))

    def touched(loss):
        encoder.zero_grad()
        loss.backward(retain_graph=True)
        return {
            name
            for name, p in encoder.named_parameters()
            if p.grad is not None and p.grad.abs().sum() > 0
        }

    reach = touched(latent[:, :4].square().sum())
    free = touched(latent[:, 4:].square().sum())
    assert any(n.startswith("reach_pool") for n in reach)
    assert not any(n.startswith(("pool.", "norm.")) for n in reach)
    assert not any(n.startswith(("reach_pool", "reach_norm")) for n in free)
    assert any(n.startswith("pool.") for n in free)
    trunk = "blocks."
    assert any(n.startswith(trunk) for n in reach) == entity_pool
    assert any(n.startswith(trunk) for n in free) != entity_pool
    # The embeddings feed the free part in both forms, and the reach part never.
    assert any(n.startswith("embed.") for n in free)
    assert not any(n.startswith("embed.") for n in reach)
