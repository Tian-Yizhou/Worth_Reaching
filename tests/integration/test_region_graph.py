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
