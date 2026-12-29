"""Plan a chain of key regions on the learned graph and hand it to a frozen executor.

From the current region the planner takes, among the regions of all demonstrations, one
that the edge test says directly follows and that is closest to the goal by learned
hops, and repeats from there until the edge test says the goal itself directly follows. A node that does
not bring the goal closer is never taken, so play that does not help success does not
enter the chain. When the goal is already one change away, or no successor helps, the
chain is empty and the executor pursues the goal directly.

Hand-set: the 0.5 edge threshold, progress of at least half a change, at most `limit`
nodes before the goal, and replanning once the next target is two changes away.
"""

from dataclasses import dataclass, field

import numpy as np

from worth_reaching.models.training import stream_seed
from worth_reaching.planning.realization import RouteFollower

EDGE, PROGRESS, OFF_PLAN = 0.5, 0.5, 2.0


@dataclass
class Chain:
    nodes: list[np.ndarray]
    hops: list[float]
    """Estimated changes to the goal from the current state, then from each node."""
    reason: str


@dataclass
class RegionGraphPlanner:
    edge: object
    value: object
    pool: np.ndarray
    test: object | None = None
    """The region test; a node in the current region is not a step."""
    limit: int = 7

    def chain(self, z: np.ndarray, g: np.ndarray) -> Chain:
        to_goal = self.value.hops(self.pool, g[None])
        here = float(self.value.hops(z[None], g[None])[0])
        nodes, hops, current = [], [here], z
        reason = "direct"
        while len(nodes) < self.limit and self.edge(current[None], g[None])[0] < EDGE:
            follows = self.edge(current[None], self.pool)
            usable = (follows >= EDGE) & (to_goal <= here - PROGRESS)
            if self.test is not None:
                usable &= self.test(current[None], self.pool) < 0.5
            if not usable.any():
                reason = "no successor" if not nodes else "chain"
                break
            index = np.flatnonzero(usable)
            # Closest to the goal; among equals, the surest edge.
            best = index[np.argmin(to_goal[index] - 0.1 * follows[index])]
            current, here = self.pool[best], float(to_goal[best])
            nodes.append(current)
            hops.append(here)
            reason = "chain"
        return Chain(nodes, hops, reason)


@dataclass
class RegionPolicy:
    """Decide at the start and on reaching the next node of the chain; follow the chain
    and the goal with the route executor. On settling in another region, keep the plan
    unless its next target is now a whole change further than planned (two changes
    away): passing states such as a cube held in the air are not regions of the graph
    and must not trigger a detour."""

    planner: RegionGraphPlanner | None
    encode: object
    test: object
    same: object
    executor: object
    tracker: object
    key: int
    decisions: list = field(default_factory=list)
    step: int = 0

    def __post_init__(self):
        self.goal = self.next_node = self.anchor = None
        self.rest_start = 0

    def _trigger(self, z) -> str | None:
        if self.step == 0:
            return "start"
        if self.planner is None:
            return None
        if (
            self.next_node is not None
            and self.test(self.next_node[None], z[None])[0] >= 0.5
        ):
            return "reached"
        if self.test(self.anchor[None], z[None])[0] < 0.5:
            self.anchor, self.rest_start = z, self.step
        elif self.rest_start and self.same.resting(self.step - self.rest_start):
            self.rest_start = 0
            if self.planner.value.hops(z[None], self.route[0][None])[0] >= OFF_PLAN:
                return "off plan"
        return None

    def __call__(self, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        if self.goal is None:
            self.goal = self.encode(goal)
        z = self.encode(obs) if self.planner is not None or self.step == 0 else None
        trigger = self._trigger(z)
        if trigger:
            self.anchor, self.rest_start = z, 0
            log = dict(step=self.step, trigger=trigger)
            nodes = []
            if self.planner is not None:
                chain = self.planner.chain(z, self.goal)
                nodes = chain.nodes
                log.update(hops=[round(h, 2) for h in chain.hops], reason=chain.reason)
            self.next_node = nodes[0] if nodes else None
            self.route = (*nodes, self.goal)
            log["nodes"] = len(nodes)
            self.decisions.append(log)
            self.follower = RouteFollower(
                self.executor,
                self.tracker,
                self.route,
                stream_seed(self.key, self.step, 2),
            )
        action = self.follower(obs)
        self.step += 1
        return action
