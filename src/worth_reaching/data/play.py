"""Offline windows for goal-conditioned trajectory completion.

Same supplies candidate locations only. Labels come from one realized continuation
of play and never from multiplying edge estimates or scoring a synthetic route.
"""

from dataclasses import dataclass

import numpy as np

from worth_reaching.data.trajectory_windows import ContinuousTrajectories

PAST = 4
SLOTS = 7  # The reference executor has eight slots including the terminal goal.


def history_rows(begins: np.ndarray, now: np.ndarray) -> np.ndarray:
    """Evenly spaced pre-action rows including the start and latest transition."""
    length = now - begins
    count = np.minimum(PAST, length)[:, None]
    index = np.arange(-PAST, 0)[None] + count
    rows = begins[:, None] + (index * (length[:, None] - 1)) // np.maximum(1, count - 1)
    return np.where(index < 0, -1, rows)


@dataclass
class Play:
    z: np.ndarray
    actions: np.ndarray
    observations: np.ndarray
    ends: np.ndarray
    points: list[np.ndarray]

    @classmethod
    def encode(
        cls, data: ContinuousTrajectories, encoder, same, episodes: int
    ) -> "Play":
        if not 1 <= episodes <= len(data.ends):
            raise ValueError("episode count outside the archive")
        ends = data.ends[:episodes]
        stop = int(ends[-1]) + 1
        obs = data.observations[:stop]
        z = encoder.encode_observations(obs).astype(np.float32)
        points = []
        for a, b in zip(np.r_[0, ends[:-1] + 1], ends):
            points.append(a + np.unique([0, *same.settled(z[a : b + 1]), b - a]))
        return cls(z, data.actions[:stop], obs, ends, points)

    def sample(
        self, count: int, limit: int, success, seed: int
    ) -> dict[str, np.ndarray]:
        """Budget is drawn before looking for a hit. Discard right-censored starts.

        Choose an endpoint of a play window, then independently replace some goals.
        Keep the window identical under replacement. Only the observed prefix of
        the window within the budget supplies the outcome. The proposed instruction
        can extend past that budget, as it can at inference.
        """
        rng = np.random.default_rng(seed)
        begins = np.r_[0, self.ends[:-1] + 1]
        usable = np.flatnonzero(self.ends - begins >= limit)
        if not len(usable):
            raise ValueError("need complete play episodes spanning the action limit")
        ep = rng.choice(usable, count)
        now = rng.integers(begins[ep], self.ends[ep] - limit + 1)
        budget = rng.integers(1, limit + 1, count)
        goal = np.empty(count, dtype=int)
        middle = np.full((count, SLOTS), -1, dtype=int)
        for i, (e, t) in enumerate(zip(ep, now)):
            rows = self.points[e]
            later = rows[(rows > t) & (rows <= t + limit)]
            if len(later):
                end = int(rng.choice(later))
            else:
                end = t + limit
            goal[i] = end
            interior = later[later < end]
            if len(interior) > SLOTS:
                interior = np.sort(rng.choice(interior, SLOTS, replace=False))
            middle[i, : len(interior)] = interior
        hindsight = rng.random(count) < 0.75
        pool = np.concatenate(self.points)
        goal[~hindsight] = rng.choice(pool, (~hindsight).sum())
        hit = np.zeros(count, bool)
        first = np.empty(count, dtype=int)
        for lo in range(0, count, 256):
            s = slice(lo, lo + 256)
            delta = np.arange(1, limit + 1)
            states = self.observations[now[s, None] + delta]
            reached = success(states, self.observations[goal[s, None]])
            hit[s] = (reached & (delta <= budget[s, None])).any(1)
            first[s] = np.where(
                hit[s], now[s] + reached.argmax(1) + 1, now[s] + limit + 1
            )
        past = history_rows(begins[ep], now)
        return dict(
            now=now,
            past=past,
            goal=goal,
            middle=middle,
            budget=budget / limit,
            hit=hit,
            first=first,
            hindsight=hindsight,
        )
