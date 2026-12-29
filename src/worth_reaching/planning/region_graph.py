"""Plan a chain of key regions on the learned graph and hand it to a frozen executor.

From the current region the planner takes, among the regions of all demonstrations, one
that the edge test says directly follows and that is closest to the goal by learned
hops, and repeats from there until the edge test says the goal itself directly follows. A node that does
not bring the goal closer is never taken, so play that does not help success does not
enter the chain. When the goal is already one change away, or no successor helps, the
chain is empty and the executor pursues the goal directly.

The chain has no length limit: requiring progress ends it. The executor reads as many
of its next points as it can (`RegionPolicy.window`) and the window slides as nodes
are reached, so no node is dropped.

`BudgetPlanner` (the main planner) chooses, from the nodes the current state can reach
directly, the one with the highest budgeted success value (`TimeValue`), with no
progress margin and no length limit: see its docstring.

`SuccessPlanner` chooses among the same direct successors, and the goal alone, by their
learned contribution to final success under the executor (`models/success_value.py`).

Hand-set: the 0.5 edge threshold, progress of at least half a change (hop planner),
replanning once the next target is two changes away, the number of proposals the
success value ranks, their temperature of one change, and the exploration share.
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
    sample: dict | None = None
    """The first choice's inputs to the success value, for trials."""
    durations: list[float] = field(default_factory=list)
    """Learned actions to reach each node from the one before (budgeted planner)."""


@dataclass
class RegionGraphPlanner:
    edge: object
    value: object
    pool: np.ndarray
    test: object | None = None
    """The region test; a node in the current region is not a step."""
    limit: int | None = None

    def chain(self, z: np.ndarray, g: np.ndarray, budget: float = 1.0) -> Chain:
        to_goal = self.value.hops(self.pool, g[None])
        here = float(self.value.hops(z[None], g[None])[0])
        nodes, hops, current = [], [here], z
        reason = "direct"
        while (self.limit is None or len(nodes) < self.limit) and self.edge(
            current[None], g[None]
        )[0] < EDGE:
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
    limit: int = 1
    """The action limit; the budget passed to the planner is the share left."""
    window: int | None = None
    """How many next points of the chain the executor reads (None: all)."""
    decisions: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    step: int = 0

    def __post_init__(self):
        self.goal = self.next_node = self.anchor = None
        self.rest_start = 0
        self.pose_next, self.due = False, None

    def _trigger(self, z) -> str | None:
        if self.step == 0:
            return "start"
        if self.planner is None:
            return None
        if self.next_node is not None:
            # A node in the region of the state it was chosen from differs only in
            # what the success test ignores (the arm's pose): it counts as reached
            # once its learned duration has passed.
            if self.pose_next:
                if self.step >= self.due:
                    return "reached"
            elif self.test(self.next_node[None], z[None])[0] >= 0.5:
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
                budget = max(0.0, 1 - self.step / self.limit)
                chain = self.planner.chain(z, self.goal, budget=budget)
                nodes = chain.nodes
                log.update(hops=[round(h, 2) for h in chain.hops], reason=chain.reason)
                if chain.sample is not None:
                    self.samples.append(dict(chain.sample, step=self.step))
            self.next_node = nodes[0] if nodes else None
            self.pose_next = bool(
                nodes and self.test(nodes[0][None], z[None])[0] >= 0.5
            )
            if self.planner is not None and chain.durations:
                self.due = self.step + max(1, round(chain.durations[0]))
                log["due"] = self.due
            self.route = (*nodes, self.goal)
            log["nodes"] = len(nodes)
            self.decisions.append(log)
            self.follower = RouteFollower(
                self.executor,
                self.tracker,
                self.route[: self.window],
                stream_seed(self.key, self.step, 2),
            )
        action = self.follower(obs)
        self.step += 1
        return action


@dataclass
class SuccessPlanner:
    """Choose the next target by its learned contribution to final success.

    The options are the nodes that directly follow the current state (edge test) in
    another region, and the goal alone. The success value ranks only proposals like
    those the trials tried: the hop planner's choice, the goal alone and `proposals`
    draws in proportion to exp(-changes to the goal through the option), the
    distribution trials explore with. Ranking all options instead takes the value's
    largest errors: in Cube Double its round-0 fit predicted 0.75 for the options it
    picked, and 0.14 succeeded. Without a success value (the first round of trials) the
    hop planner's choice is taken. With `explore`, the choice is drawn from that
    distribution instead, at that share of decisions. The hop planner extends the chain
    from the chosen node; each later node is chosen again by value when reached."""

    graph: RegionGraphPlanner
    success: object | None = None
    explore: float = 0.0
    seed: int = 0
    proposals: int = 8

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    @property
    def edge(self):
        return self.graph.edge

    @property
    def value(self):
        return self.graph.value

    def _options(self, current, g, to_goal, here, visited):
        pool, edge, test = self.graph.pool, self.graph.edge, self.graph.test
        follows = edge(current[None], pool)
        usable = follows >= EDGE
        for x in visited:
            usable &= test(x[None], pool) < 0.5
        index = np.flatnonzero(usable)
        latents = np.concatenate((pool[index], g[None]))
        hops_next = np.r_[to_goal[index], self.value.hops(g[None], g[None])]
        f = np.stack(
            (
                np.full(len(latents), here),
                hops_next,
                np.r_[follows[index], edge(current[None], g[None])],
            ),
            1,
        ).astype(np.float32)
        return latents, f

    def chain(self, z: np.ndarray, g: np.ndarray, budget: float = 1.0) -> Chain:
        to_goal = self.value.hops(self.graph.pool, g[None])
        here = float(self.value.hops(z[None], g[None])[0])
        latents, f = self._options(z, g, to_goal, here, [z])
        goal = len(latents) - 1
        hop = self.graph.chain(z, g)
        hop_pick = (
            int(np.argmin(np.abs(latents - hop.nodes[0]).sum(1))) if hop.nodes else goal
        )
        total = np.r_[1 + f[:-1, 1], max(1.0, here)]
        p = np.exp(-(total - total.min()))
        p /= p.sum()
        explored = bool(self.explore and self.rng.random() < self.explore)
        if explored:
            pick = int(self.rng.choice(len(latents), p=p))
        elif self.success is None:
            pick = hop_pick
        else:
            drawn = self.rng.choice(len(latents), self.proposals, p=p)
            options = np.unique(np.r_[hop_pick, goal, drawn])
            k = len(options)
            scores = self.success(
                np.repeat(z[None], k, 0),
                latents[options],
                np.repeat(g[None], k, 0),
                np.full(k, budget, np.float32),
                f[options],
            )
            pick = int(options[np.argmax(scores)])
        sample = dict(z=z, n=latents[pick], g=g, b=budget, f=f[pick], explored=explored)
        if pick == goal:
            return Chain([], [here], "direct", sample)
        if pick == hop_pick:
            return Chain(hop.nodes, hop.hops, "chain", sample)
        rest = self.graph.chain(latents[pick], g)
        return Chain([latents[pick], *rest.nodes], [here, *rest.hops], "chain", sample)


@dataclass
class BudgetPlanner:
    """Chain the key states that contribute most to success within the budget.

    From the current state, the options are the nodes it can reach directly (the reach
    test: their precondition regions contain it), including nodes that differ only in
    the arm's pose, and the goal itself. An option n is worth gamma^D(z, n) V(n, g,
    b - D(z, n)), zero if its learned duration D exceeds the budget b; the goal is worth
    gamma^D(z, g). The best option is taken; the chain ends when the goal is best or no
    option is worth anything, and the budget falls by each node's duration. A node is
    taken only if its own value exceeds the current state's (progress, with no margin).
    A node reached in less than one action is the current state, not an option. With `soft`,
    an option's worth is weighted by the reach test's probability instead of requiring
    it to pass 0.5.

    `value` is the hop value, kept for the policy's off-plan check."""

    reach: object
    duration: object
    time: object
    pool: np.ndarray
    limit: int
    value: object
    soft: bool = False

    @property
    def edge(self):
        return self.reach

    def _worth(self, current, targets, g, budget):
        gamma = self.time.config.gamma
        r = self.reach(current[None], targets)
        d = self.duration(current[None], targets) * self.limit
        rest = budget - d / self.limit
        v = self.time(targets, g[None], np.clip(rest, 0, None))
        worth = np.where(rest >= 0, gamma**d * v, 0.0)
        worth = worth * r if self.soft else np.where(r >= 0.5, worth, 0.0)
        return np.where(d >= 1, worth, 0.0), d, v

    def chain(self, z: np.ndarray, g: np.ndarray, budget: float = 1.0) -> Chain:
        gamma = self.time.config.gamma
        nodes, worths, durations, current = [], [], [], z
        taken = np.zeros(len(self.pool), bool)
        start = here = float(self.time(z[None], g[None], np.array([budget]))[0])
        while True:
            worth, d, v = self._worth(current, self.pool, g, budget)
            # Progress: a node is taken only if its own value exceeds the current one.
            worth[taken | (v <= here)] = 0.0
            r_goal = float(self.reach(current[None], g[None])[0])
            d_goal = float(self.duration(current[None], g[None])[0]) * self.limit
            goal = gamma**d_goal if d_goal / self.limit <= budget else 0.0
            goal = goal * r_goal if self.soft else (goal if r_goal >= 0.5 else 0.0)
            best = int(np.argmax(worth))
            if worth[best] <= goal or worth[best] <= 0:
                break
            taken[best] = True
            here = float(v[best])
            current = self.pool[best]
            budget -= d[best] / self.limit
            nodes.append(current)
            worths.append(float(worth[best]))
            durations.append(float(d[best]))
        reason = "chain" if nodes else "direct"
        return Chain(nodes, [start, *worths], reason, durations=durations)


@dataclass
class ObservedPlanner:
    """The fastest way to the goal's region through transitions the demonstrations made.

    Nodes are all key states; a node's successors are the next key states reached from
    its region in any demonstration (`models.region_graph.observed_edges`), costing the
    actions taken there. The current state and the goal join the graph through their
    `connect` most likely region-mates (the region test's ranking: its top five are right
    far more often than its 0.5 threshold). The chain is the shortest path from the
    current state to a node in the goal's region, the goal replacing that node. A
    detour stays only if no faster observed way exists; play between changes costs its
    actions and is skipped whenever another demonstration did the change faster. No
    length limit; Dijkstra visits each observed transition at most once.

    `value` is the hop value, kept for the policy's off-plan check."""

    test: object
    pool: np.ndarray
    source: np.ndarray
    target: np.ndarray
    cost: np.ndarray
    limit: int
    value: object
    connect: int = 5

    def __post_init__(self):
        order = np.argsort(self.source, kind="stable")
        self.out_target, self.out_cost = self.target[order], self.cost[order]
        self.offsets = np.searchsorted(
            self.source[order], np.arange(len(self.pool) + 1)
        )

    @property
    def edge(self):
        return self.test

    def _mates(self, x):
        p = self.test(x[None], self.pool)
        return np.argsort(-p)[: self.connect]

    def chain(self, z: np.ndarray, g: np.ndarray, budget: float = 1.0) -> Chain:
        import heapq

        starts, goals = self._mates(z), set(self._mates(g).tolist())
        if goals & set(starts.tolist()):
            return Chain([], [0.0], "direct")
        dist = np.full(len(self.pool), np.inf)
        back = np.full(len(self.pool), -1)
        heap = []
        for s in starts:
            a, b = self.offsets[s], self.offsets[s + 1]
            for t, c in zip(self.out_target[a:b], self.out_cost[a:b]):
                if c < dist[t]:
                    dist[t], back[t] = c, -1
                    heapq.heappush(heap, (float(c), int(t)))
        end = -1
        while heap:
            d, n = heapq.heappop(heap)
            if d > dist[n]:
                continue
            if n in goals:
                end = n
                break
            a, b = self.offsets[n], self.offsets[n + 1]
            for t, c in zip(self.out_target[a:b], self.out_cost[a:b]):
                if d + c < dist[t]:
                    dist[t], back[t] = d + c, n
                    heapq.heappush(heap, (d + c, int(t)))
        if end < 0:
            return Chain([], [0.0], "no path")
        path = [end]
        while back[path[-1]] >= 0:
            path.append(int(back[path[-1]]))
        path = path[::-1][:-1]  # the goal replaces the node in its region
        steps = [float(dist[path[0]])] if path else []
        steps += [float(dist[b] - dist[a]) for a, b in zip(path, path[1:])]
        total = float(dist[end])
        reason = "chain" if total <= budget * self.limit else "over budget"
        if not path:
            reason = "direct"
        return Chain([self.pool[n] for n in path], [total], reason, durations=steps)
