"""Use a completed route to condition a frozen controller on public inputs."""

import numpy as np

from worth_reaching.models.training import stream_seed
from worth_reaching.models.trajectory_jepa import Plan
from worth_reaching.planning.realization import RouteFollower


class TrajectoryPolicy:
    def __init__(
        self,
        model,
        encode,
        same,
        executor,
        tracker,
        limit: int,
        key: int,
        *,
        direct: bool = False,
        draws: int = 2,
    ):
        self.model, self.encode, self.same = model, encode, same
        self.executor, self.tracker = executor, tracker
        self.limit, self.key, self.direct, self.draws = limit, key, direct, draws
        self.history = []
        self.decisions = []
        self.goal = None
        self.step = 0
        self.next_point = None
        self.suffix = ()
        self.rest_anchor = None
        self.rest_start = 0

    def _trigger(self, z):
        if self.step == 0:
            return "start"
        if self.direct:
            return None
        if (
            self.next_point is not None
            and self.same(self.next_point[None], z[None])[0] >= 0.5
        ):
            return "reached"
        if self.same(self.rest_anchor[None], z[None])[0] < 0.5:
            self.rest_anchor = z
            self.rest_start = self.step
        elif self.rest_start and self.same.resting(self.step - self.rest_start):
            return "settled"
        return None

    def __call__(self, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        if self.goal is None:
            self.goal = self.encode(goal)
        z = None if self.direct else self.encode(obs)
        trigger = self._trigger(z)
        if trigger:
            self.rest_anchor, self.rest_start = z, 0
            targets = (self.goal,)
            log = {"step": self.step, "trigger": trigger}
            if not self.direct:
                plan = self.model.plan(
                    self.history,
                    z,
                    self.goal,
                    (self.limit - self.step) / self.limit,
                    seed=stream_seed(self.key, self.step, 1),
                    draws=self.draws,
                )
                if self.suffix:
                    # Refill the gap before the old suffix and compare against
                    # unrestricted replanning under exactly the same context.
                    local = self.model.plan(
                        self.history,
                        z,
                        self.goal,
                        (self.limit - self.step) / self.limit,
                        seed=stream_seed(self.key, self.step, 3),
                        suffix=self.suffix,
                        draws=self.draws,
                    )
                    log["unrestricted"] = len(plan.routes)
                    plan = Plan(
                        plan.routes + local.routes,
                        np.concatenate((plan.scores, local.scores)),
                    )
                targets = plan.best.targets
                self.suffix = plan.best.intermediates[1:]
                log.update(
                    lengths=[len(r.intermediates) for r in plan.routes],
                    scores=plan.scores.tolist(),
                )
            self.next_point = targets[0] if len(targets) > 1 else None
            self.decisions.append(dict(log, targets=np.stack(targets).tolist()))
            self.follower = RouteFollower(
                self.executor,
                self.tracker,
                targets,
                stream_seed(self.key, self.step, 2),
            )
        action = self.follower(obs)
        if not self.direct:
            self.history.append((z, action.copy()))
        self.step += 1
        return action
