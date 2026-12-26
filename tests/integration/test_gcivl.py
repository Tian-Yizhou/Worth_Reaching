import pytest


def _archive(np, path, seed):
    rng = np.random.default_rng(seed)
    terminals = np.arange(30) % 15 == 14
    actions = rng.uniform(-1, 1, (30, 5)).astype(np.float32)
    actions[terminals] = np.nan
    np.savez(
        path,
        observations=rng.normal(size=(30, 40)).astype(np.float32),
        actions=actions,
        terminals=terminals,
        qpos=np.full((30, 15), np.nan),
        qvel=np.full((30, 14), np.nan),
        button_states=np.full((30, 2), np.nan),
    )


def test_gcivl_batches_label_goals_within_trajectories(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from worth_reaching.data.ogbench import load_state_archive
    from worth_reaching.models.gcivl import GCIVL, GCIVLBatches, GCIVLConfig, gcivl_loss

    _archive(np, tmp_path / "play.npz", 1)
    archive = load_state_archive(
        tmp_path / "play.npz", observation_size=40, action_size=5
    )
    archive.observations[:] = np.arange(30, dtype=np.float32)[:, None]
    config = GCIVLConfig(batch_size=512, width=8, depth=1)
    batch = GCIVLBatches(archive, config, (3,))(0)
    observation, following, action, value_goal, actor_goal, reward, mask = batch
    rows = observation[:, 0].long()
    assert torch.equal(following[:, 0].long(), rows + 1)
    # Rewards are zero exactly when the value goal is the current state.
    at_goal = value_goal[:, 0].long() == rows
    assert torch.equal(reward == 0, at_goal) and torch.equal(mask == 0, at_goal)
    assert 0.1 < at_goal.float().mean() < 0.3
    # Actor goals are later states of the same trajectory.
    final = torch.where(rows < 14, torch.tensor(14), torch.tensor(29))
    goals = actor_goal[:, 0].long()
    assert bool(((goals > rows) & (goals <= final)).all())

    # Goal features replace observations as goals, row for row.
    features = np.arange(30, dtype=np.float32)[:, None] * [2.0, -1.0]
    goals = GCIVLBatches(archive, config, (3,), features)(0)
    np.testing.assert_array_equal(goals[3][:, 0], 2 * batch[3][:, 0])
    np.testing.assert_array_equal(goals[4][:, 1], -batch[4][:, 0])

    model = GCIVL(40, 40, 5, config)
    target = [value.clone() for value in model.target.parameters()]
    terms = gcivl_loss(model, batch)
    assert [error.shape for error, _ in terms] == [(512,), (512,), (512, 5)]
    assert all(
        torch.equal(before, after)
        for before, after in zip(target, model.target.parameters(), strict=True)
    )


def test_gcivl_task_success_labels_goals_by_the_success_test(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from worth_reaching.data.ogbench import load_state_archive
    from worth_reaching.models.gcivl import GCIVLBatches, GCIVLConfig, fit_gcivl

    _archive(np, tmp_path / "play.npz", 1)
    archive = load_state_archive(
        tmp_path / "play.npz", observation_size=40, action_size=5
    )
    archive.observations[:] = np.arange(30, dtype=np.float32)[:, None]

    def reached(states, goals):
        return np.abs(states[..., 0] - goals[..., 0]) <= 2

    config = GCIVLConfig(batch_size=512, width=8, depth=1, success="task")
    batch = GCIVLBatches(archive, config, (3,), None, reached)(0)
    observation, _, _, value_goal, _, reward, mask = batch
    # Any goal the test accepts ends the episode, not only the state's own row.
    near = (observation[:, 0] - value_goal[:, 0]).abs() <= 2
    assert torch.equal(reward == 0, near) and torch.equal(mask == 0, near)
    assert bool((near & (observation[:, 0] != value_goal[:, 0])).any())
    with pytest.raises(ValueError, match="success test"):
        fit_gcivl(archive, 5, config, seed=0, out=tmp_path / "missing")


def test_gcivl_standardizes_goals_by_training_statistics(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from worth_reaching.data.ogbench import load_state_archive
    from worth_reaching.models.gcivl import GCIVL, GCIVLConfig, fit_gcivl
    from worth_reaching.models.training import restore_weights, weights

    _archive(np, tmp_path / "play.npz", 2)
    archive = load_state_archive(
        tmp_path / "play.npz", observation_size=40, action_size=5
    )
    features = np.random.default_rng(0).normal(3.0, 5.0, (30, 4)).astype(np.float32)
    config = GCIVLConfig(updates=2, batch_size=16, width=8, depth=1)
    normalized = GCIVLConfig(
        updates=2, batch_size=16, width=8, depth=1, normalize_goals=True
    )
    model = fit_gcivl(
        archive, 5, normalized, seed=0, out=tmp_path / "norm", goal_features=features
    ).cpu()
    goals = model.normalize(torch.tensor(features)).numpy()
    np.testing.assert_allclose(goals.mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(goals.std(0), 1, atol=1e-4)
    # The statistics travel with the weights; a raw executor's weights are unchanged.
    restored = restore_weights(GCIVL(40, 4, 5, normalized), weights(model))
    assert torch.equal(restored.goal_scale, model.goal_scale)
    raw = GCIVL(40, 4, 5, config)
    assert "goal_mean" not in weights(raw)
    goal = torch.tensor(features[:3])
    assert torch.equal(raw.normalize(goal), goal)
