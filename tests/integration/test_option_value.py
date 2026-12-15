import pytest


def _line_archive(np):
    """Two straight trajectories along x, one step per row."""
    from worth_reaching.data.trajectory_windows import ContinuousTrajectories

    xs = np.concatenate((np.arange(40), np.arange(40)[::-1])).astype(np.float32)
    observations = np.stack((xs, np.zeros_like(xs)), axis=1)
    actions = np.zeros_like(observations)
    return ContinuousTrajectories(observations, actions, np.array([39, 79]))


def test_hindsight_options_label_first_arrival_within_the_segment():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.models.option_value import (
        NEVER,
        OptionValueConfig,
        label_options,
    )

    archive = _line_archive(np)

    def reached(states, goals):
        return np.abs(states[:, 0] - goals[:, 0]) < 0.5

    options = label_options(
        archive,
        reached,
        2000,
        max_budget=20,
        max_horizon=20,
        queries=4,
        config=OptionValueConfig(random_goal_share=0.0),
        rng=np.random.default_rng(3),
    )
    ends = archive.ends[np.searchsorted(archive.ends, options.starts)]
    assert np.all(options.starts + options.durations <= ends)
    assert np.all(options.durations <= options.budgets)
    distance = options.goals - options.starts
    # On a line the goal is first reached exactly at its hindsight offset.
    inside = distance <= options.durations
    assert np.array_equal(options.first[inside], distance[inside])
    assert np.all(options.first[~inside] == NEVER)
    goal_options = options.targets == options.goals
    assert goal_options.any() and (~goal_options).any()
    assert np.array_equal(
        options.targets[~goal_options],
        (options.starts + options.durations)[~goal_options],
    )


def test_option_value_trains_and_scores_candidates_per_head(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.models.option_value import (
        OptionValueConfig,
        fit_option_value,
        label_options,
        value_range,
    )

    archive = _line_archive(np)
    config = OptionValueConfig(
        updates=3, batch_size=32, width=16, depth=1, heads=3, options=256
    )
    options = label_options(
        archive,
        lambda states, goals: np.abs(states[:, 0] - goals[:, 0]) < 0.5,
        config.options,
        max_budget=20,
        max_horizon=20,
        queries=4,
        config=config,
        rng=np.random.default_rng(4),
    )
    value = fit_option_value(
        options, archive.observations, 20, config, seed=1, out=tmp_path
    )
    scores = value.score(
        archive.observations[0],
        archive.observations[10],
        archive.observations[[3, 6, 10]],
        np.array([3, 6, 10], dtype=np.float32),
        20,
        0.001,
    )
    assert scores.shape == (3, 3) and np.isfinite(scores).all()
    ranges = value_range(value, options, archive.observations, 0.001, size=64)
    assert len(ranges["all"]) == len(ranges["quantiles"])


def test_backup_clips_the_following_value_to_reachable_returns():
    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from worth_reaching.models.option_value import (
        NEVER,
        OptionValue,
        OptionValueConfig,
        option_value_loss,
    )

    model = OptionValue(2, 20, OptionValueConfig(width=8, depth=1, heads=2))
    latent = torch.zeros(4, 2)
    duration = torch.tensor([5, 5, 5, 5])
    budget = torch.tensor([20, 20, 20, 3])
    first = torch.tensor([NEVER, NEVER, 4, NEVER])
    cost = torch.full((4,), 0.01)
    chosen = torch.zeros(4)
    mask = torch.ones(4, 2, dtype=torch.bool)
    for following, expected in (
        (50.0, [-0.05 + 0.99, -0.05 + 0.99, 0.96, -0.03]),
        (-50.0, [-0.2, -0.2, 0.96, -0.03]),
    ):
        model.state = lambda *_, value=following: torch.full((2, 4), value)
        (error, _), _ = option_value_loss(
            model,
            (
                latent,
                latent,
                latent,
                latent,
                duration,
                budget,
                first,
                chosen,
                cost,
                mask,
            ),
        )
        q = model.option(latent, latent, latent, duration, budget, cost).T
        assert torch.allclose(q - error, torch.tensor(expected)[:, None], atol=1e-5)


def test_planner_switches_to_a_cached_candidate_and_falls_back_to_the_goal():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.planning.options import Option, OptionPlanner, PlannerConfig

    class Codec:
        def encode(self, values):
            return values

    class Completion:
        config = type("C", (), {"history": 2})()
        codec = Codec()
        mean, scale = np.zeros(2, np.float32), np.ones(2, np.float32)

    class Value:
        """Values each candidate by its first latent coordinate, with fixed spread."""

        def score(self, state, goal, latents, durations, budget, cost):
            base = latents[:, 0].astype(np.float64)
            return np.stack((base - 0.01, base + 0.01))

        def state_score(self, states, goal, budget, cost):
            base = states[:, 0].astype(np.float64)
            return np.stack((base - 0.01, base + 0.01))

    acted = []
    planner = OptionPlanner(
        Completion(),
        Value(),
        lambda observation, latent: acted.append(latent.copy()) or np.zeros(2),
        key=0,
        limit=50,
        config=PlannerConfig(subgoals=False),
        action_size=2,
    )
    goal = np.array([0.5, 0.0], np.float32)
    planner(np.zeros(2, np.float32), goal)
    assert planner.current.option.goal and planner.log.triggers == {"start": 1}
    better = Option(np.array([2.0, 0.0], np.float32), 10, planner.step)
    planner.cache.append(better)
    planner(np.zeros(2, np.float32), goal)
    assert planner.current.option is better and planner.log.switches == 1
    (switch,) = planner.log.switch_log
    assert switch["value"] == pytest.approx(2.0)
    assert switch["previous_value"] == pytest.approx(0.5)
    np.testing.assert_array_equal(acted[-1], better.latent)
    for _ in range(10):
        planner(np.zeros(2, np.float32), goal)
    # The switched option's duration ran out, so the planner decided again.
    assert planner.log.triggers.get("duration") == 1
    assert [d["trigger"] for d in planner.log.decisions] == ["start", "duration"]

    # Exploration draws among sampled candidates and never the terminal goal, even
    # when the goal has the highest value.
    explorer = OptionPlanner(
        Completion(),
        Value(),
        lambda observation, latent: np.zeros(2),
        key=0,
        limit=50,
        config=PlannerConfig(explore=1.0, interrupt=False),
        action_size=2,
    )
    sampled = [
        Option(np.array([0.1 * i, 0.0], np.float32), 5, 0, source=i % 2)
        for i in range(4)
    ]
    explorer._propose = lambda goal, remaining, *_: list(sampled)
    for _ in range(20):
        explorer(np.zeros(2, np.float32), np.array([3.0, 0.0], np.float32))
    assert explorer.log.decisions and not any(d["goal"] for d in explorer.log.decisions)
    assert all(d["explored"] for d in explorer.log.decisions)
    assert all(d["goal_value"] == pytest.approx(3.0) for d in explorer.log.decisions)
    first = explorer.log.decisions[0]
    assert first["candidates"] == 5 and first["spread"] == pytest.approx(0.01)
    assert first["sampled_median"] == pytest.approx(0.15)
    # Each head values the goal, the other head's first choice, at 3 -/+ 0.01.
    assert first["holdout_value"] == pytest.approx(3.0)

    # Random-first draws a sampled candidate at the start only, then plans greedily.
    first_only = OptionPlanner(
        Completion(),
        Value(),
        lambda observation, latent: np.zeros(2),
        key=0,
        limit=50,
        config=PlannerConfig(explore_first=True, interrupt=False),
        action_size=2,
    )
    first_only._propose = lambda goal, remaining, *_: list(sampled)
    for _ in range(20):
        first_only(np.zeros(2, np.float32), np.array([3.0, 0.0], np.float32))
    start, *later = first_only.log.decisions
    assert start["explored"] and not start["goal"]
    assert later and all(d["goal"] and not d["explored"] for d in later)

    # Commit-first keeps the first option for its whole duration even when a cached
    # candidate is far better, then switches and decides as usual.
    committed = OptionPlanner(
        Completion(),
        Value(),
        lambda observation, latent: np.zeros(2),
        key=0,
        limit=50,
        config=PlannerConfig(commit_first=True),
        action_size=2,
    )
    committed._propose = lambda goal, remaining, *_: [
        Option(option.latent, option.duration, committed.step, source=option.source)
        for option in sampled
    ]
    target = np.array([0.0, 0.0], np.float32)
    committed(np.zeros(2, np.float32), target)
    first_option = committed.current.option
    assert not first_option.goal and first_option.duration == 5
    committed.cache.append(Option(np.array([2.0, 0.0], np.float32), 30, committed.step))
    for _ in range(4):
        committed(np.zeros(2, np.float32), target)
    assert committed.current.option is first_option and not committed.log.switches
    committed(np.zeros(2, np.float32), target)
    assert [d["trigger"] for d in committed.log.decisions] == ["start", "duration"]
    end = committed.log.commit_end
    assert end["step"] == 5 and end["duration"] == 5 and not end["goal"]
    assert end["start_to_latent"] == end["reached_to_latent"] == pytest.approx(0.3)
    assert end["state_value_latent"] == pytest.approx(0.3)
    assert end["state_value_reached"] == pytest.approx(0.0)
    # The new decision replaced the cache; past the first option switching resumes.
    committed.cache.append(Option(np.array([2.0, 0.0], np.float32), 30, committed.step))
    committed(np.zeros(2, np.float32), target)
    assert committed.log.switches == 1


def test_attempts_split_an_episode_at_each_pursued_option_and_stop_at_success():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from worth_reaching.evaluation.options import attempts
    from worth_reaching.models.option_value import NEVER

    def encode(values):
        return np.asarray(values, np.float32)[:, :1] * 10

    trajectory = np.arange(11, dtype=np.float32)[:, None].repeat(2, axis=1)
    latents = [np.full(1, value, np.float32) for value in (1, 2, 3)]
    policy = SimpleNamespace(
        completion=SimpleNamespace(encode_observations=encode),
        log=SimpleNamespace(
            pursued=list(
                zip((0, 4, 9), latents, (4, 10, 11), (True, False, True), strict=True)
            )
        ),
    )
    goal = np.full(2, 7, np.float32)
    found = attempts(policy, trajectory, goal, 6, limit=20)
    # The option started at step 9 began after the success at step 6. The option that
    # succeeded keeps its commanded duration (10), not the two actions it took.
    np.testing.assert_array_equal(found.durations, [4, 10])
    np.testing.assert_array_equal(found.budgets, [20, 16])
    np.testing.assert_array_equal(found.first, [NEVER, 2])
    np.testing.assert_array_equal(found.states[:, 0], [0, 40])
    np.testing.assert_array_equal(found.landings[:, 0], [40, 60])
    np.testing.assert_array_equal(found.targets[:, 0], [1, 2])
    np.testing.assert_array_equal(found.goals[:, 0], [70, 70])
    np.testing.assert_array_equal(found.chosen, [True, False])
    unfinished = attempts(policy, trajectory, goal, None, limit=20)
    np.testing.assert_array_equal(unfinished.durations, [4, 5, 1])
    assert np.all(unfinished.first == NEVER)


def test_posterior_value_bootstraps_every_backup_and_fits_only_value_choices(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from torch import nn

    from worth_reaching.evaluation.options import OnlineConfig, OptionRunConfig, correct
    from worth_reaching.models.option_value import (
        NEVER,
        OptionAttempts,
        OptionValue,
        OptionValueConfig,
        label_options,
        option_value_loss,
        restore_option_value,
    )
    from worth_reaching.models.training import weights

    config = OptionValueConfig(
        updates=3, batch_size=32, width=8, depth=1, heads=2, options=256
    )
    model = OptionValue(2, 20, config).split_posterior()
    assert not any(p.requires_grad for p in model.v.parameters())
    for head in model.v_posterior:
        [m for m in head.modules() if isinstance(m, nn.Linear)][-1].bias.data += 0.3
    latent = torch.zeros(2, 2)
    landing = torch.ones(2, 2)
    duration, budget = torch.tensor([5, 5]), torch.tensor([20, 20])
    first, cost = torch.tensor([NEVER, NEVER]), torch.full((2,), 0.01)
    chosen, mask = torch.tensor([1.0, 0.0]), torch.ones(2, 2, dtype=torch.bool)
    (error, _), (_, state_mask) = option_value_loss(
        model,
        (latent, latent, latent, landing, duration, budget, first, chosen, cost, mask),
    )
    q = model.option(latent, latent, latent, duration, budget, cost)
    left = torch.tensor([15, 15])
    for prior, uses in ((False, True), (True, False)):
        following = model.state(landing, latent, left, cost, prior=prior)
        expected = -0.05 + following.clamp(-0.15, 0.99)
        assert torch.allclose(q - error.T, expected, atol=1e-5) == uses
    # Only the planner's value choices fit the posterior V.
    assert state_mask.tolist() == [[True, True], [False, False]]

    archive = _line_archive(np)
    options = label_options(
        archive,
        lambda states, goals: np.abs(states[:, 0] - goals[:, 0]) < 0.5,
        config.options,
        max_budget=20,
        max_horizon=20,
        queries=4,
        config=config,
        rng=np.random.default_rng(4),
    )
    offline = OptionValue(2, 20, config)
    count = 6
    collected = OptionAttempts(
        archive.observations[:count],
        archive.observations[10:11].repeat(count, axis=0),
        archive.observations[3 : 3 + count],
        archive.observations[2 : 2 + count],
        np.full(count, 2, np.int32),
        np.full(count, 20, np.int32),
        np.full(count, NEVER, np.int32),
        np.arange(count) % 2 == 0,
    )
    run = OptionRunConfig(
        value=config, online=OnlineConfig(rounds=1, updates=3, posterior=True)
    )
    corrected, _ = correct(
        lambda value, index: (
            [
                {
                    "arm": "collect",
                    "steps": 1,
                    "success": False,
                    "first_success_step": None,
                    "decisions": 1,
                    "goal_choices": 0,
                }
            ],
            [collected],
            [],
        ),
        offline,
        options,
        archive.observations,
        20,
        run,
        seed=lambda index: index,
        out=tmp_path,
    )
    saved = weights(corrected)
    for name, value in weights(offline).items():
        if name.startswith("v."):
            np.testing.assert_array_equal(saved[name], value)
    assert any(
        not np.array_equal(saved[name], saved["v." + name[len("v_posterior.") :]])
        for name in saved
        if name.startswith("v_posterior.")
    )
    restored = restore_option_value(2, 20, config, saved)
    assert restored.v_posterior is not None


def test_goal_head_fits_outcomes_and_subgoals_continue_with_the_better_of_v_and_g():
    from dataclasses import replace

    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from worth_reaching.models.option_value import (
        NEVER,
        HindsightOptions,
        OptionBatches,
        OptionValue,
        OptionValueConfig,
        Returns,
        option_value_loss,
    )

    config = OptionValueConfig(width=8, depth=1, heads=2, goal_head=True)
    model = OptionValue(2, 20, config)
    latent = torch.zeros(3, 2)
    duration, budget = torch.tensor([5, 5, 5]), torch.tensor([20, 20, 20])
    first, cost = torch.full((3,), NEVER), torch.full((3,), 0.01)
    mask = torch.ones(3, 2, dtype=torch.bool)
    model.state = lambda *_: torch.full((2, 3), 0.2)
    model.goal = lambda state, *_: torch.full((2, len(state)), 0.5)
    goal_budget = torch.tensor([10, 10, 10])
    goal_first = torch.tensor([4, NEVER, 2])
    valid = torch.tensor([True, True, False])
    (q_error, _), _, (g_error, g_mask) = option_value_loss(
        model,
        (latent, latent, latent, latent, duration, budget, first, torch.zeros(3))
        + (latent, latent, goal_budget, goal_first, valid, cost, mask),
    )
    q = model.option(latent, latent, latent, duration, budget, cost).T
    # The subgoal continues with max(V, G) = 0.5 after its 5 actions.
    assert torch.allclose(q - q_error, torch.tensor(-0.05 + 0.5), atol=1e-5)
    # The ablations continue with V alone or with G alone, here above V.
    for continuation, v, following in (("v", 0.2, 0.2), ("goal", 0.7, 0.5)):
        model.config = replace(config, continuation=continuation)
        model.state = lambda *_, v=v: torch.full((2, 3), v)
        (error, _), *_ = option_value_loss(
            model,
            (latent, latent, latent, latent, duration, budget, first, torch.zeros(3))
            + (latent, latent, goal_budget, goal_first, valid, cost, mask),
        )
        assert torch.allclose(q - error, torch.tensor(-0.05 + following), atol=1e-5)
    model.config = config
    with pytest.raises(ValueError):
        OptionValueConfig(continuation="goal")
    # G's targets are outcomes: reached after 4 actions, or the budget spent.
    np.testing.assert_allclose((0.5 - g_error)[:2, 0].numpy(), [0.96, -0.1], atol=1e-6)
    assert g_mask[:, 0].tolist() == [True, True, False]

    # Offline, G fits only archive goal options shown to their outcome; online, only
    # goal trials.
    options = HindsightOptions(
        starts=np.array([0, 1, 2]),
        targets=np.array([5, 6, 4]),
        durations=np.array([3, 3, 2]),
        budgets=np.array([3, 9, 9]),
        goals=np.array([5, 6, 7]),
        first=np.array([NEVER, NEVER, NEVER], np.int32),
    )
    latents = np.arange(10, dtype=np.float32)[:, None].repeat(2, axis=1)
    batch = OptionBatches(
        options,
        latents,
        OptionValueConfig(batch_size=64, heads=2, goal_head=True),
        (0,),
    )(0)
    assert set(batch[8][:, 0].tolist()) == {0.0}  # only start 0 runs its whole budget
    trials = Returns(
        latents[[3]],
        latents[[8]],
        np.array([7], np.int32),
        np.array([2], np.int32),
        np.zeros(1, bool),
    )
    batch = OptionBatches(
        options,
        latents,
        OptionValueConfig(batch_size=64, heads=2, goal_head=True),
        (0,),
        trials=trials,
    )(0)
    assert set(batch[8][:, 0].tolist()) == {3.0}
    assert set(batch[11].tolist()) == {2}


def test_policy_iteration_fits_v_on_the_greedy_planners_latest_returns_only(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from worth_reaching.evaluation.options import (
        COLLECT,
        COLLECT_GOAL,
        COLLECT_GREEDY,
        OnlineConfig,
        OptionRunConfig,
        correct,
    )
    from worth_reaching.models.option_value import (
        NEVER,
        HindsightOptions,
        OptionAttempts,
        OptionBatches,
        OptionValue,
        OptionValueConfig,
        Returns,
        option_value_loss,
    )

    config = OptionValueConfig(
        width=8, depth=1, heads=2, goal_head=True, continuation="policy"
    )
    model = OptionValue(2, 20, config)
    latent = torch.zeros(3, 2)
    duration, budget = torch.tensor([5, 5, 5]), torch.tensor([20, 20, 20])
    first, cost = torch.full((3,), NEVER), torch.full((3,), 0.01)
    mask = torch.ones(3, 2, dtype=torch.bool)
    model.state = lambda state, *_: torch.full((2, len(state)), 0.3)
    model.goal = lambda state, *_: torch.full((2, len(state)), 0.8)
    rows = (latent, latent, torch.tensor([10, 10, 10]), torch.tensor([4, NEVER, 2]))
    (q_error, _), (v_error, v_mask), _ = option_value_loss(
        model,
        (latent, latent, latent, latent, duration, budget, first, torch.zeros(3))
        + (*rows, torch.ones(3, dtype=torch.bool))
        + (*rows, torch.tensor([True, True, False]), cost, mask),
    )
    q = model.option(latent, latent, latent, duration, budget, cost).T
    # A subgoal continues with V, the planner's own value, even though G is higher.
    assert torch.allclose(q - q_error, torch.tensor(-0.05 + 0.3), atol=1e-5)
    # V's targets are the returns: reached after 4 actions, or the budget spent.
    np.testing.assert_allclose((0.3 - v_error)[:2, 0].numpy(), [0.96, -0.1], atol=1e-6)
    assert v_mask[:, 0].tolist() == [True, True, False]

    # Generation 0 is direct pursuit: without the planner's returns V fits G's rows.
    options = HindsightOptions(
        starts=np.array([0, 1, 2]),
        targets=np.array([5, 6, 4]),
        durations=np.array([3, 3, 2]),
        budgets=np.array([3, 9, 9]),
        goals=np.array([5, 6, 7]),
        first=np.array([NEVER, NEVER, NEVER], np.int32),
    )
    latents = np.arange(10, dtype=np.float32)[:, None].repeat(2, axis=1)
    batch_config = OptionValueConfig(
        batch_size=64, heads=2, goal_head=True, continuation="policy"
    )
    batch = OptionBatches(options, latents, batch_config, (0,))(0)
    for column in range(8, 13):
        assert torch.equal(batch[column], batch[column + 5])

    def returns(state, planner, first=2):
        return Returns(
            latents[[state]],
            latents[[8]],
            np.array([7], np.int32),
            np.array([first], np.int32),
            np.array([planner]),
        )

    batch = OptionBatches(
        options,
        latents,
        batch_config,
        (0,),
        trials=returns(3, False),
        returns=returns(1, True),
    )(0)
    assert set(batch[8][:, 0].tolist()) == {3.0} and set(batch[13][:, 0].tolist()) == {
        1.0
    }

    # Online, goal trials accumulate over rounds while V sees the latest returns only.
    run = OptionRunConfig(
        value=replace(batch_config, width=8, depth=1, updates=2, batch_size=8),
        online=OnlineConfig(rounds=2, episodes=1, updates=2),
    )
    assert run.collection.floor and run.collection.explore > 0
    arms = run.collection_arms(1.0)
    assert list(arms) == [COLLECT, COLLECT_GOAL, COLLECT_GREEDY]
    greedy = arms[COLLECT_GREEDY][1]
    assert greedy.floor and greedy.explore == 0 and greedy.surprise == 1.0
    with pytest.raises(ValueError):
        OptionRunConfig(value=batch_config, online=OnlineConfig(posterior=True))
    attempt = OptionAttempts(
        *(latents[[0]],) * 4,
        *(np.array([value], np.int32) for value in (3, 9, NEVER)),
        np.ones(1, bool),
    )
    fitted = []

    def collect(value, index):
        rows = [
            {"arm": arm, "steps": 5, "success": index == 1, "decisions": 1}
            | {"first_success_step": 5, "goal_choices": 0}
            for arm in (COLLECT, COLLECT_GOAL, COLLECT_GREEDY)
        ]
        state = 4 + index
        return rows, [attempt], [returns(2, False), returns(state, True, 2 + index)]

    import worth_reaching.evaluation.options as module

    real = module.fit_option_value

    def spy(*args, **kwargs):
        fitted.append((kwargs["trials"], kwargs["returns"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "fit_option_value", spy)
    _, rounds = correct(
        collect,
        OptionValue(2, 20, run.value),
        options,
        latents,
        20,
        run,
        seed=lambda index: index,
        out=tmp_path,
    )
    assert [len(trials) for trials, _ in fitted] == [1, 2]
    assert [returns.states[:, 0].tolist() for _, returns in fitted] == [[4.0], [5.0]]
    assert [r["greedy_success"] for r in rounds] == [0.0, 1.0]
    assert [r["planner_returns"] for r in rounds] == [1, 1]
    assert [r["goal_trials"] for r in rounds] == [1, 2]
    saved = np.load(tmp_path / "goal-trials.npz")
    assert saved["planner"].tolist() == [False, True, False, True]

    # Generation 0 can be the executor's direct pursuit: round 0 fits V on goal trials.
    fitted.clear()
    _, rounds = correct(
        collect,
        OptionValue(2, 20, run.value),
        options,
        latents,
        20,
        replace(run, online=replace(run.online, direct_first=True)),
        seed=lambda index: index,
        out=tmp_path,
    )
    assert [returns.states[:, 0].tolist() for _, returns in fitted] == [[2.0], [5.0]]
    assert [r["v_fitted_on"] for r in rounds] == ["goal_trials", "planner_returns"]
    with pytest.raises(ValueError):
        OptionRunConfig(online=OnlineConfig(direct_first=True))


def test_restored_trials_try_the_goal_and_commit_to_the_chosen_subgoal():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.evaluation.options import Branch, restored_trials
    from worth_reaching.models.option_value import NEVER, goal_trials

    # A walk on a line: the executor steps one unit toward its latent; success at 6.
    position = {"x": 0.0}

    def restore(snapshot):
        position["x"] = snapshot

    def step(action):
        position["x"] += action
        observation = np.array([position["x"]], np.float32)
        return observation, position["x"] == 6, False

    def act(observation, latent):
        return float(np.sign(latent[0] - observation[0]))

    def encode(values):
        return np.asarray(values, np.float32)

    goal = np.array([6.0], np.float32)
    branches = [
        Branch(2, 2.0, np.array([2.0], np.float32), np.array([3.0]), 5, True),
        Branch(4, -3.0, np.array([-3.0], np.float32), np.array([0.0]), 5, False),
    ]
    attempts, trials, spent = restored_trials(
        branches, restore, step, act, encode, goal, limit=10, stride=1
    )
    (attempt,) = attempts
    # The subgoal at 3 is held for its 5 actions, then the goal is tried from there.
    assert attempt.landings[0, 0] == 3 and attempt.durations[0] == 5
    assert attempt.first[0] == NEVER and not attempt.chosen[0]
    budgets = [t.budgets.tolist() for t in trials]
    firsts = [t.first.tolist() for t in trials]
    assert budgets[0] == [8, 7, 6, 5] and firsts[0] == [4, 3, 2, 1]
    assert budgets[1] == [3, 2, 1] and firsts[1] == [3, 2, 1]  # just enough left
    assert budgets[2] == [6, 5, 4, 3, 2, 1] and firsts[2] == [NEVER] * 6
    assert spent == 4 + 5 + 3 + 6
    # A pursuit that succeeds leaves out the states from the success on.
    suffix = goal_trials(encode, np.arange(4.0)[:, None], goal, 3, 10, 2)
    assert suffix.budgets.tolist() == [10, 8] and suffix.first.tolist() == [3, 1]


def test_planner_ranks_the_goal_by_the_goal_head():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from worth_reaching.planning.options import Option, OptionPlanner, PlannerConfig

    value = SimpleNamespace(
        score=lambda state, goal, latents, *_: np.zeros((2, len(latents))),
        goal_score=lambda *_: np.array([0.4, 0.6]),
        g=object(),
    )
    planner = OptionPlanner.__new__(OptionPlanner)
    planner.value, planner.config, planner.step = value, PlannerConfig(), 0
    options = [
        Option(np.zeros(2, np.float32), 5, 0),
        Option(np.ones(2, np.float32), 9, 0, goal=True),
    ]
    heads = planner._score(np.zeros(2), np.ones(2), options, 9)
    np.testing.assert_array_equal(heads, [[0.0, 0.4], [0.0, 0.6]])


def test_floor_leaves_the_goal_only_on_held_out_advantage_and_snap_uses_the_bank():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.planning.options import Option, OptionPlanner, PlannerConfig

    class Codec:
        def encode(self, values):
            return values

    class Completion:
        config = type("C", (), {"history": 2})()
        codec = Codec()
        mean, scale = np.zeros(2, np.float32), np.ones(2, np.float32)

    class Value:
        """Head i values a candidate by its i-th latent coordinate."""

        def score(self, state, goal, latents, durations, budget, cost):
            return latents.T.astype(np.float64)

    def planner(floor, candidates):
        result = OptionPlanner(
            Completion(),
            Value(),
            lambda observation, latent: np.zeros(2),
            key=0,
            limit=50,
            config=PlannerConfig(floor=floor),
            action_size=2,
        )
        result._propose = lambda goal, remaining, *_: [
            Option(np.array(latent, np.float32), 10, result.step)
            for latent in candidates
        ]
        return result

    goal = np.array([0.5, 0.5], np.float32)
    # Each sampled candidate is high on one head only: the mean prefers it to the
    # goal, but the head that did not choose it values it below the goal.
    noisy = [[2.0, 0.0], [0.0, 2.0]]
    greedy = planner(False, noisy)
    greedy(np.zeros(2, np.float32), goal)
    assert not greedy.current.option.goal
    floored = planner(True, noisy)
    floored(np.zeros(2, np.float32), goal)
    assert floored.current.option.goal
    (decision,) = floored.log.decisions
    assert decision["detour_advantage"] == pytest.approx(-0.5)
    # A cached candidate beats the goal by more than the heads' spread (2.0 against
    # 0.5, spread 0.2), so the usual rule would switch; held out, its advantage is
    # (-0.5 + 1.3) / 2 = 0.4 against a spread of 0.9, so the floor keeps the goal.
    floored.cache.append(Option(np.array([2.2, 1.8], np.float32), 10, floored.step))
    floored(np.zeros(2, np.float32), goal)
    assert floored.current.option.goal and not floored.log.switches
    unfloored = planner(False, noisy)
    unfloored.config = PlannerConfig(subgoals=False)
    unfloored(np.zeros(2, np.float32), goal)
    unfloored.cache = list(floored.cache)
    unfloored(np.zeros(2, np.float32), goal)
    assert unfloored.log.switches == 1
    # Both heads agree on a candidate above the goal: the floor leaves the goal.
    agreed = planner(True, [[1.2, 1.2], [0.1, 0.1]])
    agreed(np.zeros(2, np.float32), goal)
    np.testing.assert_allclose(agreed.current.option.latent, [1.2, 1.2])
    assert agreed.log.decisions[0]["detour_advantage"] == pytest.approx(0.7)

    with pytest.raises(ValueError):
        PlannerConfig(floor=True, subgoals=False)
    with pytest.raises(ValueError):
        OptionPlanner(
            Completion(),
            Value(),
            lambda observation, latent: np.zeros(2),
            key=0,
            limit=50,
            config=PlannerConfig(snap=True),
            action_size=2,
        )
    bank = np.array([[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]], np.float32)
    snapping = OptionPlanner(
        Completion(),
        Value(),
        lambda observation, latent: np.zeros(2),
        key=0,
        limit=50,
        config=PlannerConfig(snap=True),
        action_size=2,
        bank=bank,
    )
    np.testing.assert_array_equal(
        snapping._snap(np.array([[0.9, 1.2], [4.0, 4.0]], np.float32)),
        [[1.0, 1.0], [5.0, 5.0]],
    )


def test_restored_decisions_also_try_the_candidates_a_maximum_would_pick():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from worth_reaching.evaluation.options import Branch, branch_point, restored_trials
    from worth_reaching.planning.options import Option

    # The value ranks two sampled candidates above the goal and chose the goal.
    options = [
        Option(np.array([0.0], np.float32), 2, 0),
        Option(np.array([5.0], np.float32), 3, 0),
        Option(np.array([9.0], np.float32), 4, 0),
        Option(np.array([6.0], np.float32), 10, 0, goal=True),
    ]
    policy = SimpleNamespace(
        log=SimpleNamespace(decisions=[{"step": 0, "goal": True, "explored": False}]),
        current=SimpleNamespace(option=options[3]),
        cache=options,
        ranked=np.array([0.3, 0.9, 0.1, 0.2]),
        history=[],
    )
    branch = branch_point(policy, 2.0, np.array([2.0], np.float32))
    assert not branch.subgoal
    assert [(latent.tolist(), k) for latent, k in branch.others] == [
        ([5.0], 3),
        ([0.0], 2),
    ]

    position = {"x": 0.0}

    def restore(snapshot):
        position["x"] = snapshot

    def step(action):
        position["x"] += action
        return np.array([position["x"]], np.float32), position["x"] == 6, False

    def act(observation, latent):
        return float(np.sign(latent[0] - observation[0]))

    def encode(values):
        return np.asarray(values, np.float32)

    goal = np.array([6.0], np.float32)
    chosen = Branch(
        2, 2.0, np.array([2.0], np.float32), np.array([3.0]), 5, True, branch.others
    )
    for candidates, landings, spent in (
        (1, [[3.0]], 4 + 5 + 3),
        (2, [[3.0], [5.0]], 4 + 5 + 3 + 3),
        (3, [[3.0], [5.0], [0.0]], 4 + 5 + 3 + 3 + 2),
    ):
        attempts, trials, used = restored_trials(
            [chosen], restore, step, act, encode, goal, 10, 1, candidates
        )
        assert [a.landings[0].tolist() for a in attempts] == landings
        assert used == spent and len(trials) == 2  # goal trials only for the choice
    # Where the goal was chosen, every slot goes to the candidates ranked above it.
    attempts, _, used = restored_trials(
        [branch], restore, step, act, encode, goal, 10, 1, 2
    )
    assert [a.landings[0].tolist() for a in attempts] == [[5.0], [0.0]]
    assert used == 4 + 3 + 2
    assert not any(a.chosen[0] for a in attempts)


def test_arrival_ends_a_subgoal_the_outcome_head_judges_reached():
    np = pytest.importorskip("numpy")
    from types import SimpleNamespace

    from worth_reaching.planning.options import (
        Option,
        OptionPlanner,
        PlannerConfig,
        Selected,
    )

    def arrival(states, latent, budget):
        return np.array([0.9 if latent[0] > 0 else 0.1])

    completion = SimpleNamespace(
        config=SimpleNamespace(history=2), reach=object(), arrival=arrival
    )
    config = PlannerConfig(arrival=0.5, interrupt=False)
    planner = OptionPlanner(completion, None, None, 0, 100, config, action_size=1)
    state = np.zeros(1, np.float32)
    for latent, goal, trigger in ((1.0, False, "arrival"), (-1.0, False, None),
                                  (1.0, True, None)):  # fmt: skip
        option = Option(np.full(1, latent, np.float32), 50, 0, goal=goal)
        planner.current = Selected(option, 0.0, 0.0)
        assert planner._trigger(state, state, 100) == trigger
    completion.reach = None
    with pytest.raises(ValueError, match="outcome head"):
        OptionPlanner(completion, None, None, 0, 100, config, action_size=1)


def test_chain_values_a_route_by_its_hops_and_the_goal_as_one_hop():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from worth_reaching.planning.options import Option, OptionPlanner, PlannerConfig

    # A hop from a to b within k succeeds with probability 0.5 per unit of |b - a| on
    # the first coordinate beyond 1, else 1: long jumps are unlikely.
    def hop_score(states, goals, budgets):
        gap = np.abs(goals[:, 0] - states[:, 0])
        p = np.where(gap <= 1, 1.0, 0.5 ** (gap - 1))
        return np.stack((p, p))

    value = SimpleNamespace(hop_score=hop_score, g=object())
    config = PlannerConfig(
        chain=True, time_cost=0.0, hop_limit=20, min_hop=1, skip_reached=None
    )
    planner = OptionPlanner.__new__(OptionPlanner)
    planner.value, planner.config, planner.step = value, config, 0
    target = np.array([4.0], np.float32)
    # Route A steps 0 -> 1 -> 2 -> 3 -> 4 (every hop certain); route B jumps 0 -> 3
    # first. Both end at the goal.
    routes = np.array([[[1.0], [2.0], [3.0]], [[3.0], [3.0], [3.0]]], np.float32)
    offsets = np.array([10, 20, 30])
    chains = planner._chains(routes, offsets, 40, target, 0, np.zeros(1))
    assert [c.duration for c in chains] == [10, 10]
    assert all(c.span == 30 for c in chains)
    np.testing.assert_allclose(chains[0].tail, [1.0, 1.0])
    heads = planner._score(np.zeros(1), target, chains, 40)
    # Route B's first hop spans 3: probability 0.25; route A's chain is certain.
    np.testing.assert_allclose(heads[0], [1.0, 0.25])
    # With a time cost, success is worth 1 - λ × the chain's span and failure costs
    # the whole remaining budget.
    planner.config = PlannerConfig(
        chain=True, time_cost=0.01, hop_limit=20, min_hop=1, skip_reached=None
    )
    heads = planner._score(np.zeros(1), target, chains, 40)
    np.testing.assert_allclose(heads[0], [1 - 0.4, 0.25 * 0.6 - 0.75 * 0.4])
    # A first hop shorter than `min_hop` is merged into the next one.
    planner.config = PlannerConfig(
        chain=True, time_cost=0.0, min_hop=15, skip_reached=None
    )
    (merged, _) = planner._chains(routes, offsets, 40, target, 0, np.zeros(1))
    assert merged.duration == 20 and merged.span == 20
    np.testing.assert_allclose(merged.latent, [2.0])
    # A point whose region the current state is already in is skipped too: here the
    # outcome head says the state at 1.5 is in the regions of 1 and 2.
    planner.config = PlannerConfig(chain=True, time_cost=0.0, min_hop=1)
    planner.completion = SimpleNamespace(
        arrival=lambda states, goal, budget: (
            np.abs(states[:, 0] - goal[0]) <= 0.5
        ).astype(float)
    )
    (skipped, jumped) = planner._chains(
        routes, offsets, 40, target, 0, np.ones(1) * 1.5
    )
    assert skipped.duration == 30 and skipped.span == 10
    np.testing.assert_allclose(skipped.latent, [3.0])
    np.testing.assert_allclose(skipped.tail, [1.0, 1.0])
    assert jumped.duration == 10
    # The goal alone is one hop from the current state.
    planner.config = config
    goal = Option(target, 40, 0, goal=True)
    assert planner._score(np.zeros(1), target, [goal], 40)[0, 0] == pytest.approx(
        0.5**3
    )
    with pytest.raises(ValueError):
        PlannerConfig(chain=True, floor=True)
    with pytest.raises(ValueError):
        OptionPlanner(
            SimpleNamespace(config=SimpleNamespace(history=2)),
            SimpleNamespace(g=None),
            None,
            0,
            50,
            PlannerConfig(chain=True),
            action_size=1,
        )


def test_chain_planner_values_the_goal_as_a_hop_within_the_hop_limit():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from worth_reaching.planning.options import Option, OptionPlanner, PlannerConfig

    completion = SimpleNamespace(
        config=SimpleNamespace(history=2),
        codec=SimpleNamespace(encode=lambda values: values),
        mean=np.zeros(1, np.float32),
        scale=np.ones(1, np.float32),
    )
    spans = []

    def hop_score(states, goals, budgets):
        spans.append(np.asarray(budgets).tolist())
        return np.full((2, len(states)), 0.9)

    planner = OptionPlanner(
        completion,
        SimpleNamespace(hop_score=hop_score, g=object()),
        lambda observation, latent: np.zeros(1),
        key=0,
        limit=30,
        config=PlannerConfig(
            chain=True, hop_limit=20, interrupt=False, skip_reached=None
        ),
        action_size=1,
    )
    planner._propose = lambda goal, remaining, *_: [
        Option(np.ones(1, np.float32), 5, planner.step, tail=np.ones(2), span=0)
    ]
    goal = np.full(1, 3.0, np.float32)
    planner(np.zeros(1, np.float32), goal)
    (first,) = planner.log.decisions
    # The goal competes from the start, valued over the hop limit, not the 30
    # actions that remain.
    assert first["goal_value"] is not None and spans[0] == [5, 20]
    # Equal values: the first candidate, the chain, is pursued for its 5 actions.
    assert not planner.current.option.goal
    planner.current = None
    planner._propose = lambda goal, remaining, *_: [
        Option(np.ones(1, np.float32), 5, planner.step, tail=np.zeros(2), span=0)
    ]
    planner(np.zeros(1, np.float32), goal)
    # A chain that cannot finish loses to the goal, which is decided anew after
    # the hop limit.
    assert planner.current.option.goal and planner.current.option.duration == 20
    for _ in range(20):
        planner(np.zeros(1, np.float32), goal)
    assert planner.log.decisions[-1]["trigger"] == "duration"


def test_chain_follow_pursues_the_next_point_on_arrival_and_the_goal_last():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from worth_reaching.planning.options import (
        OptionPlanner,
        PlannerConfig,
        PlannerLog,
        Selected,
    )

    def hop_score(states, goals, budgets):
        # Certain within 1.5, likely within 6.5, unlikely beyond.
        gap = np.abs(goals[:, 0] - states[:, 0])
        p = np.where(gap <= 1.5, 1.0, np.where(gap <= 6.5, 0.2, 0.05))
        return np.stack((p, p))

    value = SimpleNamespace(hop_score=hop_score, g=object())
    planner = OptionPlanner.__new__(OptionPlanner)
    planner.value, planner.step, planner.follower = value, 0, None
    planner.config = PlannerConfig(chain=True, follow=True, min_hop=1, time_cost=0.0)
    planner.completion = SimpleNamespace(
        arrival=lambda states, goal, budget: (
            np.abs(states[:, 0] - goal[0]) <= 0.5
        ).astype(float)
    )
    planner.log, planner.cache = PlannerLog(), []
    target = np.array([9.0], np.float32)
    routes = np.array([[[1.0], [2.0], [3.0]]], np.float32)
    (chain,) = planner._chains(
        routes, np.array([10, 20, 30]), 40, target, 0, np.zeros(1)
    )
    np.testing.assert_allclose(chain.tail, [0.2, 0.2])
    planner.current = Selected(chain, 0.0, 0.0)
    # Arrived at 1 early: pursue 2 next, for the span of the hop from 1 to 2; the
    # goal alone, 8 away, is worth less (0.05 against 0.2).
    planner.step = 4
    assert planner._trigger(np.ones(1), target, 36) is None
    option = planner.current.option
    np.testing.assert_allclose(option.latent, [2.0])
    assert option.duration == 10 and option.span == 20
    np.testing.assert_allclose(option.tail, [0.2, 0.2])
    # Already in the regions of 2 and 3 at once: skip to the goal.
    planner.current.option.latent = np.array([3.0], np.float32)
    planner.current.option.rest = np.array([[3.2]], np.float32)
    planner.current.option.spans = np.array([10, 10])
    planner.current.option.hops = np.full((2, 2), 0.5)
    planner.step = 9
    assert planner._trigger(np.full(1, 3.0), target, 31) is None
    assert planner.current.option.goal
    assert planner.log.triggers["advance"] == 2
    # Near the goal, the goal alone beats the chain's next point 3 back.
    planner.current.option = chain
    chain.latent = np.array([8.0], np.float32)
    chain.rest = np.array([[5.0]], np.float32)
    chain.spans = np.array([10, 10])
    chain.hops = np.full((2, 2), 0.2)
    chain.start, chain.duration = planner.step, 10
    assert planner._trigger(np.full(1, 8.0), target, 30) is None
    assert planner.current.option.goal and planner.current.option.duration == 30
    with pytest.raises(ValueError):
        PlannerConfig(follow=True)


def test_chain_ablation_values_by_the_direct_g():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from worth_reaching.planning.options import OptionPlanner, PlannerConfig

    # As above: a hop is certain within 1 on the first coordinate, else halves per unit.
    def hop_score(states, goals, budgets):
        gap = np.abs(goals[:, 0] - states[:, 0])
        p = np.where(gap <= 1, 1.0, 0.5 ** (gap - 1))
        return np.stack((p, p))

    planner = OptionPlanner.__new__(OptionPlanner)
    planner.value = SimpleNamespace(hop_score=hop_score, g=object())
    planner.step = 0
    target, state = np.array([4.0], np.float32), np.zeros(1)
    # Route A steps 0 -> 1 -> 2 -> 3 -> 4; route C first moves away, to -2.
    routes = np.array([[[1.0], [2.0], [3.0]], [[-2.0], [2.0], [3.0]]], np.float32)
    offsets = np.array([10, 20, 30])
    # Direct: after its first point, a chain is valued by G from there to the goal.
    planner.config = PlannerConfig(
        chain=True, time_cost=0.0, min_hop=1, skip_reached=None, chain_value="direct"
    )
    direct, _ = planner._chains(routes, offsets, 40, target, 0, state)
    np.testing.assert_allclose(direct.tail, [0.25, 0.25])
    assert direct.span == 30
    with pytest.raises(ValueError):
        PlannerConfig(chain_value="other")


def test_chain_values_value_every_route_point_as_a_chain_within_the_hop_limit():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from worth_reaching.planning.options import Option, OptionPlanner, PlannerConfig

    # As above: a hop is certain within 1 on the first coordinate, else halves per unit.
    def hop_score(states, goals, budgets):
        gap = np.abs(goals[:, 0] - states[:, 0])
        p = np.where(gap <= 1, 1.0, 0.5 ** (gap - 1))
        return np.stack((p, p))

    planner = OptionPlanner.__new__(OptionPlanner)
    planner.value = SimpleNamespace(hop_score=hop_score, g=object())
    planner.step = 0
    planner.config = PlannerConfig(
        chain_values=True, time_cost=0.0, hop_limit=25, skip_reached=None
    )
    target, state = np.array([4.0], np.float32), np.zeros(1)
    # Route A steps 0 -> 1 -> 2 -> 3 -> 4; route B jumps to 3 first.
    routes = np.array([[[1.0], [2.0], [3.0]], [[3.0], [3.0], [3.0]]], np.float32)
    offsets = np.array([10, 20, 30])
    options = planner._chain_candidates(routes, offsets, 40, target, 0, state)
    # Every point within the hop limit of 25 actions is a candidate, pursued for its
    # offset, with the earlier points as its predicted path.
    assert [(o.duration, o.span) for o in options] == [(10, 30), (20, 20)] * 2
    assert len(options[1].path) == 1
    np.testing.assert_allclose(options[0].tail, [1.0, 1.0])
    heads = planner._score(state, target, options, 40)
    # A to 1, to 2 (the hop 0 -> 2 spans 2: 0.5), B to 3 (0.25) and on.
    np.testing.assert_allclose(heads[0], [1.0, 0.5, 0.25, 0.25])
    # The goal competes as a hop of at most `hop_limit` actions; the floor still
    # works when no sampled candidate is left.
    goal = planner._goal_option(target, 40)
    assert goal.duration == 25
    planner.config = PlannerConfig(
        chain_values=True, time_cost=0.0, hop_limit=5, skip_reached=None
    )
    assert planner._chain_candidates(routes, offsets, 40, target, 0, state) == []
    assert planner._detour(np.ones((2, 1)), 0)[0] is None
    assert isinstance(goal, Option)
    with pytest.raises(ValueError):
        PlannerConfig(chain_values=True, chain=True)


def test_event_chains_keep_key_changes_and_time_them_by_the_duration_model():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from worth_reaching.planning.options import OptionPlanner, PlannerConfig

    def hop_score(states, goals, budgets):
        gap = np.abs(goals[:, 0] - states[:, 0])
        p = np.where(gap <= 1, 1.0, 0.5 ** (gap - 1))
        return np.stack((p, p))

    planner = OptionPlanner.__new__(OptionPlanner)
    planner.value = SimpleNamespace(hop_score=hop_score, g=object())
    # Regions of radius 1; every hop takes 10 actions.
    planner.completion = SimpleNamespace(
        config=SimpleNamespace(max_action_budget=None, max_horizon=1000),
        reach=lambda budget: torch.tensor([[1.0]]),
        hop_durations=lambda origins, changes: np.full(len(origins), 10),
    )
    planner.step = 0
    planner.config = PlannerConfig(chain=True, events=True, time_cost=0.0)
    target, state = np.array([5.0], np.float32), np.zeros(1, np.float32)
    # Route A changes region at 2 and at 4; route B never leaves the start's region.
    routes = np.array(
        [[[0.5], [2.0], [2.3], [4.0]], [[0.2], [0.4], [0.6], [0.8]]], np.float32
    )
    (chain,) = planner._event_chains(routes, 50, target, 0, state)
    np.testing.assert_allclose(chain.latent, [2.0])
    assert chain.duration == 10 and chain.span == 40
    np.testing.assert_allclose(chain.rest, [[4.0]])
    np.testing.assert_array_equal(chain.spans, [10, 30])
    # Hops 2 -> 4 (gap 2: 0.5) and 4 -> 5 (1.0).
    np.testing.assert_allclose(chain.tail, [0.5, 0.5])
    with pytest.raises(ValueError):
        PlannerConfig(events=True)


def test_key_changes_cut_where_the_trajectory_leaves_the_anchor_region():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from worth_reaching.models.key_changes import key_changes

    latents = np.array([[0.0], [0.5], [1.5], [1.8], [2.4], [3.0], [3.1]])
    assert key_changes(latents, 1.0, 0, 6) == [2, 5]
    assert key_changes(latents, 1.0, 3, 6) == [5]
    assert key_changes(latents, 1.0, 0, 1) == []


def test_dp_values_rank_candidates_by_reach_times_the_dp_value_after_them():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from worth_reaching.planning.options import Option, OptionPlanner, PlannerConfig

    def hop_score(states, goals, budgets):
        gap = np.abs(goals[:, 0] - states[:, 0])
        p = np.where(gap <= 1, 1.0, 0.5 ** (gap - 1))
        return np.stack((p, p))

    # V*: halves with every unit left to the target, whatever the budget.
    chains = SimpleNamespace(
        heads=2,
        score=lambda states, targets, budgets: np.stack(
            [0.5 ** np.abs(targets[:, 0] - states[:, 0])] * 2
        ),
    )
    planner = OptionPlanner.__new__(OptionPlanner)
    planner.value = SimpleNamespace(
        hop_score=hop_score, g=object(), goal_score=lambda *a: np.array([0.9, 0.9])
    )
    planner.chain_value = chains
    planner.completion = SimpleNamespace(
        config=SimpleNamespace(max_horizon=1000, queries=8)
    )
    planner.step = 0
    planner.config = PlannerConfig(dp="reach_g", floor=True, time_cost=0.0)
    state, target = np.zeros(1), np.array([4.0], np.float32)
    options = [
        Option(np.array([1.0], np.float32), 10, 0),
        Option(np.array([3.0], np.float32), 30, 0),
        Option(target, 90, 0, goal=True),
    ]
    heads = planner._score(state, target, options, 90)
    # Reach 1 (1.0) then 0.5**3; reach 3 (0.25) then 0.5; the goal one hop of 90 - 80.
    np.testing.assert_allclose(heads[0][:2], [0.125, 0.125])
    np.testing.assert_allclose(heads[0][2], 0.125)  # gap 4 -> 0.5**3
    planner.config = PlannerConfig(dp="reach_dp", dp_goal="oneshot", time_cost=0.0)
    heads = planner._score(state, target, options, 90)
    np.testing.assert_allclose(heads[0], [0.5 * 0.125, 0.125 * 0.5, 0.9])
    with pytest.raises(ValueError):
        PlannerConfig(dp="reach_g", chain=True)
    with pytest.raises(ValueError):
        PlannerConfig(dp="other")


def test_chain_value_targets_take_the_held_out_best_and_iterate(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")

    from worth_reaching.models.chain_value import (
        ChainTargets,
        ChainValue,
        ChainValueConfig,
        fit_round,
        held_out_best,
        round_targets,
    )
    from worth_reaching.models.training import load_weights, save_weights

    # Head 0 alone loves candidate 0; the other heads prefer candidate 1, so head 0's
    # target is its own value of candidate 1.
    candidates = np.array([[[0.6, 0.2]], [[0.1, 0.6]], [[0.1, 0.9]]], np.float32)
    np.testing.assert_allclose(held_out_best(candidates)[:, 0], [0.2, 0.6, 0.9])

    rng = np.random.default_rng(0)
    n, c, size = 64, 3, 4
    data = ChainTargets(
        states=rng.normal(size=(n, size)).astype(np.float32),
        targets=rng.normal(size=(n, size)).astype(np.float32),
        budgets=np.full(n, 100, np.int32),
        other=np.zeros(n, bool),
        first_points=rng.normal(size=(n, c, size)).astype(np.float32),
        first_offsets=np.full(n, 10, np.int32),
        first_hops=np.full((2, n, c), 0.5, np.float32),
        products=np.full((2, n, c), 0.2, np.float32),
    )
    labels = round_targets(data, None)
    np.testing.assert_allclose(labels, 0.2)
    config = ChainValueConfig(updates=50, batch_size=16, width=16, depth=1)
    value = fit_round(
        data, labels, config, 750, 0, torch.device("cpu"), log=lambda _: None
    )
    # A later round adds candidates, hop 0.5 times the previous value: each head's
    # target is one of its own candidate values.
    later = round_targets(data, value)
    tails = value.score(
        data.first_points.reshape(-1, size), np.repeat(data.targets, c, 0), 90
    ).reshape(2, n, c)
    own = np.concatenate([data.products, 0.5 * tails], axis=-1)
    assert later.shape == (2, n)
    assert np.all(np.isclose(own, later[..., None], atol=1e-5).any(-1))
    save_weights(tmp_path / "v.pt", value.weights)
    again = ChainValue.from_weights(load_weights(tmp_path / "v.pt"))
    np.testing.assert_allclose(
        again.score(data.states, data.targets, data.budgets),
        value.score(data.states, data.targets, data.budgets),
        rtol=1e-5,
    )


def test_arms_that_need_a_further_model_run_only_when_named():
    pytest.importorskip("torch")
    from worth_reaching.evaluation.options import (
        OptionRunConfig,
        option_arms,
        select_arms,
    )
    from worth_reaching.models.option_value import OptionValueConfig

    arms = option_arms(
        OptionRunConfig(value=OptionValueConfig(goal_head=True)), (), floor=True
    )
    further = {
        name
        for name in arms
        if "chain_events" in name or "dp_floor" in name or "_route@" in name
    }
    assert len(further) == 5
    assert list(select_arms(arms, None)) == [n for n in arms if n not in further]
    assert set(select_arms(arms, tuple(further))) == further
