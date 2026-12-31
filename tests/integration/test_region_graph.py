"""Regions, direct successions and chains on a toy lock-and-drawer world.

Facts: lock (1 = unlocked) and drawer (1 = open). The drawer moves only while unlocked.
A third coordinate is an arm that the success test ignores. Play dances with the arm
between changes; the planner must keep the unlock and skip the dances.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from worth_reaching.models.region_graph import (  # noqa: E402
    Graph,
    HopConfig,
    fit_edge_test,
    fit_hop_value,
    fit_region_test,
    load,
    region_mates,
    region_sequences,
    save,
)
from worth_reaching.planning.region_graph import RegionGraphPlanner  # noqa: E402


def _success(states, goals):
    return (np.abs(states[..., :2] - goals[..., :2]) < 0.5).all(-1)


def _play(episodes=300, changes=12, seed=0):
    rng = np.random.default_rng(seed)
    rows, ends = [], []
    for _ in range(episodes):
        lock, drawer = rng.integers(0, 2), 0
        for _ in range(changes):
            # Dance: rows that move only the arm.
            for _ in range(rng.integers(0, 3)):
                rows.append([lock, drawer, rng.normal()])
            if lock == 1 and rng.random() < 0.5:
                drawer = 1 - drawer
            else:
                lock = 1 - lock
            rows.append([lock, drawer, rng.normal()])
        ends.append(len(rows) - 1)
    return np.asarray(rows, np.float32), np.asarray(ends)


def _every_row(z):
    return list(range(1, len(z)))


@pytest.fixture(scope="module")
def fitted():
    obs, ends = _play()
    test = fit_region_test(
        obs, ends, obs, _success, updates=600, seed=1, batch_size=512
    )
    seqs = region_sequences(obs, ends, _every_row, test)
    graph = Graph(seqs)
    config = HopConfig(
        width=64,
        depth=2,
        updates=2500,
        batch_size=256,
        target_rate=0.02,
        candidates=16,
    )
    edge = fit_edge_test(obs, graph, updates=1500, seed=3, batch_size=512)
    value, _ = fit_hop_value(obs, obs, graph, _success, config, edge, seed=2)
    return obs, ends, test, edge, seqs, graph, value


def test_dances_leave_no_node_and_consecutive_nodes_differ(fitted):
    obs, ends, _, _, seqs, _, _ = fitted
    assert sum(len(s) for s in seqs) < 0.7 * len(obs)
    for s in seqs:
        facts = obs[s, :2]
        assert (np.abs(np.diff(facts, axis=0)).sum(1) == 1).all()


def test_hops_follow_the_lock_rule(fitted):
    *_, value = fitted
    locked_closed = np.array([0, 0, 0.3], np.float32)
    unlocked_closed = np.array([1, 0, -1.0], np.float32)
    locked_open = np.array([0, 1, 0.0], np.float32)
    h = value.hops(
        np.stack([locked_closed, unlocked_closed, locked_closed]),
        np.stack([unlocked_closed, locked_open, locked_open]),
    )
    assert h[0] == pytest.approx(1, abs=0.5)
    assert h[1] == pytest.approx(2, abs=0.6)
    assert h[2] == pytest.approx(3, abs=0.7)


def test_chain_keeps_the_needed_changes_in_order_and_round_trips(fitted, tmp_path):
    obs, _, test, edge, _, graph, value = fitted
    save(tmp_path / "g.pt", test, edge, value, obs[graph.rows])
    test, edge, value, pool = load(tmp_path / "g.pt")
    assert edge(np.array([[0, 0, 0.1]]), np.array([[0, 1, 0.5]]))[0] < 0.5
    assert edge(np.array([[0, 0, 0.1]]), np.array([[1, 0, 0.5]]))[0] >= 0.5
    planner = RegionGraphPlanner(edge, value, pool)
    start = np.array([0, 0, 1.2], np.float32)
    goal = np.array([0, 1, -0.4], np.float32)
    chain = planner.chain(start, goal)
    facts = [tuple(np.rint(n[:2]).astype(int)) for n in chain.nodes]
    assert facts == [(1, 0), (1, 1)]
    near = np.array([1, 0, 0.0], np.float32)
    assert planner.chain(near, np.array([1, 1, 2.0], np.float32)).nodes == []


def test_region_mates_come_from_other_demonstrations_in_the_same_region():
    obs, ends = _play(episodes=40)
    rows = np.arange(0, len(obs), 7)
    mates = region_mates(obs, ends, _success, rows, seed=0, samples=400, workers=1)
    episode = np.searchsorted(ends, np.arange(len(obs)))
    found = mates >= 0
    assert found[:, 0].mean() > 0.9
    r = np.broadcast_to(rows[:, None], mates.shape)[found]
    m = mates[found]
    assert _success(obs[m], obs[r]).all() and (episode[m] != episode[r]).all()


def _choices(planner, starts, goal):
    """Every option at each start, with its features."""
    rows = []
    for z in starts:
        to_goal = planner.value.hops(planner.graph.pool, goal[None])
        here = float(planner.value.hops(z[None], goal[None])[0])
        latents, f = planner._options(z, goal, to_goal, here, [z])
        for n, fi in zip(latents, f):
            rows.append((z, n, fi))
    return rows


@pytest.mark.parametrize("helps", ["detour", "direct"])
def test_success_planner_follows_learned_contribution_not_hops(fitted, helps):
    from worth_reaching.models.success_value import fit_success
    from worth_reaching.planning.region_graph import SuccessPlanner

    obs, _, test, edge, _, graph, value = fitted
    hop = RegionGraphPlanner(edge, value, obs[graph.rows], test)
    planner = SuccessPlanner(hop)
    rng = np.random.default_rng(0)
    goal = np.array([0, 1, 0.0], np.float32)
    starts = [np.array([0, 0, a], np.float32) for a in rng.normal(size=40)]
    rows = _choices(planner, starts, goal)
    is_goal = np.array([np.allclose(n, goal) for _, n, _ in rows])
    y = is_goal if helps == "direct" else ~is_goal
    samples = dict(
        z=np.stack([r[0] for r in rows]),
        n=np.stack([r[1] for r in rows]),
        g=np.repeat(goal[None], len(rows), 0),
        b=np.full(len(rows), 0.8, np.float32),
        f=np.stack([r[2] for r in rows]),
        y=y.astype(np.float32),
        episode=np.arange(len(rows)) // 3,
    )
    success, report = fit_success(samples, updates=400, seed=0, batch_size=128)
    assert report["held_out_auc"] > 0.9
    planner = SuccessPlanner(hop, success)
    chain = planner.chain(np.array([0, 0, 0.7], np.float32), goal, budget=0.8)
    assert (chain.reason == "direct") == (helps == "direct")
    if helps == "detour":
        assert tuple(np.rint(chain.nodes[0][:2]).astype(int)) == (1, 0)
    assert chain.sample["b"] == pytest.approx(0.8)


def test_budget_planner_on_all_key_states_keeps_the_rule_and_skips_dances(fitted):
    from worth_reaching.models.region_graph import (
        Reach,
        TimeConfig,
        fit_duration,
        fit_reach_test,
        fit_time_value,
        region_ids,
    )
    from worth_reaching.planning.region_graph import BudgetPlanner

    obs, ends, test, _, seqs, graph, value = fitted
    begins = np.r_[0, ends[:-1] + 1]
    keys = [np.arange(a, b + 1) for a, b in zip(begins, ends)]
    nodes = Graph(keys)
    pairs = Reach(nodes, region_ids(keys, seqs))
    reach = fit_reach_test(obs, pairs, updates=1500, seed=4, batch_size=512)
    # Two changes (unlock, then open) are not one step; one change is.
    assert reach(np.array([[0, 0, 0.2]]), np.array([[1, 1, -0.3]]))[0] < 0.5
    assert reach(np.array([[0, 0, 0.2]]), np.array([[1, 0, -0.3]]))[0] >= 0.5
    limit = 60
    duration = fit_duration(obs, pairs, limit, updates=800, seed=5, batch_size=512)
    i, j = pairs.near(2000, np.random.default_rng(0))
    taken = nodes.rows[j] - nodes.rows[i]
    learned = duration(obs[nodes.rows[i]], obs[nodes.rows[j]]) * limit
    assert np.median(learned) <= np.median(taken) + 0.5
    config = TimeConfig(
        width=64, depth=2, updates=2500, batch_size=256, target_rate=0.02, candidates=16
    )
    time, _ = fit_time_value(
        obs, obs, nodes, _success, config, reach, duration, limit, seed=6
    )
    planner = BudgetPlanner(reach, duration, time, obs[nodes.rows], limit, value)
    chain = planner.chain(
        np.array([0, 0, 1.2], np.float32), np.array([0, 1, -0.4], np.float32)
    )
    facts = [tuple(np.rint(n[:2]).astype(int)) for n in chain.nodes]
    changes = [f for k, f in enumerate(facts) if k == 0 or f != facts[k - 1]]
    assert changes == [(1, 0), (1, 1)]
    assert len(chain.durations) == len(chain.nodes)


def test_observed_planner_uses_only_demonstrated_transitions(fitted):
    from worth_reaching.models.region_graph import observed_edges
    from worth_reaching.planning.region_graph import ObservedPlanner

    obs, ends, test, _, _, _, value = fitted
    begins = np.r_[0, ends[:-1] + 1]
    nodes = Graph([np.arange(a, b + 1) for a, b in zip(begins, ends)])
    mates = region_mates(
        obs, ends, _success, nodes.rows, seed=0, samples=400, workers=1
    )
    source, target, cost = observed_edges(nodes, mates, ends)
    facts = np.rint(obs[nodes.rows, :2])
    assert (np.abs(facts[target] - facts[source]).sum(1) <= 1).all()
    assert (cost >= 1).all()
    planner = ObservedPlanner(test, obs[nodes.rows], source, target, cost, 60, value)
    chain = planner.chain(
        np.array([0, 0, 1.2], np.float32), np.array([0, 1, -0.4], np.float32)
    )
    seen = [tuple(np.rint(n[:2]).astype(int)) for n in chain.nodes]
    changes = [f for k, f in enumerate(seen) if k == 0 or f != seen[k - 1]]
    assert changes[:2] == [(1, 0), (1, 1)]
    assert len(chain.durations) == len(chain.nodes)


def test_successor_planner_keeps_the_unlock_and_skips_dances(fitted):
    # Here the observations are the latents (the encoder is the identity). Play is
    # not segmented: every row, dances included, is a possible subgoal.
    from worth_reaching.models.region_graph import TimeConfig
    from worth_reaching.models.successor import (
        FlowConfig,
        Play,
        fit_step_duration,
        fit_successor_flow,
        fit_successor_value,
    )
    from worth_reaching.planning.region_graph import SuccessorPlanner

    obs, ends, test, *_ = fitted
    play, limit = Play(ends), 60
    flow, _ = fit_successor_flow(
        obs,
        play,
        # Near and far later states make a richer distribution than one next change:
        # a width-64 flow blurred the facts (37% of samples within 0.25 of 0 or 1,
        # against 96% at this size).
        FlowConfig(updates=4000, batch_size=256, width=128, dropout=0.0),
        limit,
        seed=8,
    )
    duration = fit_step_duration(obs, play, limit, updates=800, seed=9, batch_size=512)
    # One action per change here, against about 30 in the benchmarks: discount
    # each action more, so one extra change costs as much as there.
    config = TimeConfig(
        gamma=0.8, width=64, depth=2, updates=2500, batch_size=256, target_rate=0.02
    )
    time, _ = fit_successor_value(
        obs,
        obs,
        play,
        _success,
        config,
        flow,
        duration,
        limit,
        encode=lambda x: x,
        seed=10,
        samples=8,
    )
    planner = SuccessorPlanner(
        flow, duration, time, test, limit, lambda x: x, samples=32, seed=1
    )
    start, goal = np.array([0, 0, 1.2], np.float32), np.array([0, 1, -0.4], np.float32)
    # The value rises at the unlock and the opening, not at a dance.
    v = time(
        np.array([[0, 0, -1.0], [1, 0, 0.3], [1, 1, 0.3]], np.float32),
        goal[None],
        np.ones(3),
    )
    here = float(time(start[None], goal[None], np.ones(1))[0])
    assert abs(v[0] - here) < 0.1 and here < v[1] < v[2]
    chain = planner.chain(start, goal)
    facts = [tuple(np.rint(n[:2]).astype(int)) for n in [start, *chain.nodes]]
    # How coarse a step is, is the model's: in play, unlocking and opening in one
    # step is as fast as in two, so the chain may be empty. A node never opens the
    # drawer while locked, and no node is a dance (every node changes a fact).
    assert not chain.nodes or facts[1][0] == 1
    assert all(a != b for a, b in zip(facts, facts[1:]))
    assert chain.reason in ("chain", "direct")
    assert len(chain.durations) == len(chain.nodes)


class _Stuck:
    """A planner whose plan loses worth as the budget runs out, with nodes never
    attained until `reach` actions have passed."""

    def __init__(self, reach=None):
        self.reach, self.calls, self.step = reach, [], 0

    def plan_worth(self, z, g, budget, node):
        return budget

    def attained(self, z, g, budget, node):
        return self.reach is not None and budget <= 1 - self.reach / 100

    def chain(self, x, goal, budget=1.0, history=(), keep=None):
        from worth_reaching.planning.region_graph import Chain

        self.calls.append(dict(history=len(history), keep=keep is not None))
        node = np.zeros(3, np.float32)
        return Chain([node, node], [0.5, 0.6], "chain", durations=[5, 5], states=[x, x])


class _Executor:
    def plans(self, state, route, seed):
        return np.zeros((1, 2, 3), np.float32), np.array([[8, 16]])


class _Tracker:
    def act(self, state, key, steps):
        return np.zeros(2, np.float32)


def _policy(planner):
    from worth_reaching.planning.region_graph import SuccessorPolicy

    return SuccessorPolicy(
        planner, lambda x: np.asarray(x), _Executor(), _Tracker(), key=0, limit=100
    )


def test_successor_policy_checks_the_plan_at_every_action():
    # Nothing changes and no event happens: the plan's worth falls with the budget,
    # so the next action already replans, keeping the plan's next node as an option.
    planner = _Stuck()
    policy = _policy(planner)
    policy(np.zeros(3, np.float32), np.ones(3, np.float32))
    follower = policy.follower
    for _ in range(2):
        policy(np.zeros(3, np.float32), np.ones(3, np.float32))
    triggers = [d["trigger"] for d in policy.decisions]
    assert triggers == ["start", "worse", "worse"]
    assert planner.calls[1]["keep"] and planner.calls[1]["history"] == 1
    # The replans kept the next node: the executor was not restarted.
    assert policy.follower is follower


def test_successor_policy_passes_a_node_once_its_worth_is_attained():
    planner = _Stuck(reach=2)
    planner.plan_worth = lambda z, g, budget, node: 1.0
    policy = _policy(planner)
    for _ in range(4):
        policy(np.zeros(3, np.float32), np.ones(3, np.float32))
    # At the third action both nodes are attained: they leave the route together,
    # the state joins the history, and no replan is needed.
    assert [d["trigger"] for d in policy.decisions] == ["start"]
    assert policy.nodes == [] and policy.passed == 2 and len(policy.history) == 2


class _Value:
    """V by a table on the first coordinate; the ensemble spreads by `spread`."""

    class config:
        gamma = 0.99

    def __init__(self, table, spread):
        self.table, self.spread = table, spread

    def bounds(self, z, g, b):
        v = np.array([self.table[round(float(x[0]))] for x in np.atleast_2d(z)])
        return v - self.spread, v + self.spread

    def __call__(self, z, g, b):
        return self.bounds(z, g, b)[0]


def _fixed_planner(candidates, table, spread):
    from worth_reaching.planning.region_graph import SuccessorPlanner

    class Fixed(SuccessorPlanner):
        def __post_init__(self):
            pass

        def _successors(self, context, goal):
            # From the start, the candidates; from anywhere else, only the goal.
            if len(context) == 1:
                return np.asarray(candidates, np.float32), False
            return np.asarray([goal], np.float32), False

    return Fixed(
        flow=None,
        duration=lambda a, b: np.full(len(b), 0.05),
        time=_Value(table, spread),
        test=lambda a, b: (np.abs(np.asarray(a) - np.asarray(b)).sum(-1) < 0.5) * 1.0,
        limit=100,
        encode=lambda x: np.asarray(x, np.float32),
    )


def test_equal_ways_do_not_become_separate_subgoals():
    # Start 0, goal 3. Candidate 1 is a node on the way; candidate 3 is in the goal's
    # region. Both are worth about the same: the node is not added.
    start, goal = np.zeros(2, np.float32), np.full(2, 3, np.float32)
    table = {0: 0.5, 1: 0.97, 3: 0.95}
    planner = _fixed_planner([[1, 1], [3, 3]], table, spread=0.03)
    chain = planner.chain(start, goal)
    assert chain.nodes == [] and chain.reason == "direct"
    # Clearly better through the node (beyond the value's own spread): it is added.
    planner = _fixed_planner([[1, 1], [3, 3]], {0: 0.5, 1: 0.99, 3: 0.6}, spread=0.03)
    chain = planner.chain(start, goal)
    assert len(chain.nodes) == 1 and chain.nodes[0][0] == 1
