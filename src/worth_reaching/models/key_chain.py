"""Chains of goal-conditioned key changes: what a goal needs, proposed and valued as a
whole.

A key change is a change that raises the probability of reaching the final goal. It is
neither a large change of state nor a difference from the goal. Play that leaves the
probability where it was (the arm wandering, a cube moved from one spot to another
that is not the goal, the window opened and closed again) is not one, so a chain only
holds what the goal needs.

Three models learn from the demonstrations, in the abstract latent:

- `ReachNet` gives P(s, g): the probability of reaching the goal g from the state s
  within the action limit. It is learned from whole demonstrations: a demonstration
  that comes to a state alike g (the success test, both ways) after s shows that s
  can reach g, directly or not. No budget input: with the full limit, getting closer
  to the goal without changing anything does not raise it.
- The chain of a demonstration from row t to a goal g is the demonstration's key
  points (its first row, the states that rest after a change, `Same.settled`, and its
  last row) between t and where it reaches g, each kept when its P(., g) is higher
  than that of every earlier state from t on: every step of a chain raises the
  probability of reaching the goal. No threshold: `Same` gives the candidates, P their
  order.
- `ChainCompletion` proposes the chain from the current state to a goal: up to
  `CHAIN` slots, the goal last and repeated after it, given the history (the key
  points passed so far) and the goal. A flow over all slots at once, trained with
  some slots given, so later subgoals can be held fixed while earlier ones are filled.
  It is first trained on the demonstrations' chains, then to fill masked slots with
  what makes the chain value highest (best of `improve_candidates` fills, the
  demonstration's own among them).
- `ChainValue` gives the probability of reaching the goal within a budget along the
  given chain, conditioned jointly on the history, the current state, the whole chain
  and the goal.

Value labels come from the demonstrations in two ways:

- Observed: whether the demonstration reaches the goal within the budget; its chain
  toward the goal (toward a goal it never reaches: its key points within the limit
  that raise P(., goal)).
- Joined: where a demonstration reaches a key point that another demonstration also
  has, the chain goes on along the other one, and its value is the product of the
  conditional probabilities, as the chain rule gives it: reaching the joint along the
  first part, times reaching the goal from the joint along the rest, with the first
  part as history and the budget the first part took subtracted. Both factors are the
  value's own estimates (bootstrapped). The joint must itself be a key change for the
  goal.

The reach network, the completion and the value stop at the update where their loss on
the validation demonstrations is lowest.

Hand-set: `CHAIN` = 10 slots, `PAST` = 4 key points of history, the networks' sizes,
the share of training samples with given slots (half, each slot given with
probability 0.3); reach goals: half a later key point of the same demonstration, half
any key point; chain goals: 0.5 a later key point of the same demonstration within the
limit, 0.25 a match of one in another demonstration, 0.25 any key point; budgets
uniform up to the limit; half the value samples joined, after
the first tenth of the value updates; validation every 2000 updates; fine-tuning the
completion: `improve_candidates` = 16 fills, each slot before the goal masked with
probability 0.5, half of each batch still imitation.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from worth_reaching.models.training import load_weights, save_weights, weights
from worth_reaching.models.transformer import sinusoid

CHAIN = 10
PAST = 4


def key_points(same, latents: np.ndarray) -> list[int]:
    """Offsets of one demonstration's key points: its first row, the states that rest
    after a change (`Same.settled`) and its last row."""
    return sorted({0, *same.settled(latents), len(latents) - 1})


def raises(start: np.ndarray, later: np.ndarray) -> np.ndarray:
    """Which of the `later` probabilities [n, k] (in order, -inf where absent) are
    higher than the `start` one [n] and every earlier one."""
    running = np.maximum.accumulate(np.concatenate((start[:, None], later), 1), 1)
    return later > running[:, :-1]


@dataclass(frozen=True)
class Chains:
    """Key points of every demonstration, as rows of the archive, and which key points
    the success test cannot tell apart."""

    points: list[np.ndarray]
    """Per demonstration, its key-point rows in order."""
    begins: np.ndarray
    ends: np.ndarray
    alike: tuple[np.ndarray, np.ndarray]
    """CSR (offsets, rows) over all key points in order: the key points (of any
    demonstration, itself included) the success test cannot tell from each one."""
    every: np.ndarray
    """All key-point rows in order."""
    usable: np.ndarray
    """Demonstrations with at least two key points."""

    @classmethod
    def build(cls, data, latents: np.ndarray, same, success) -> "Chains":
        begins = data.ends - data.episode_lengths
        points = [
            b + np.array(key_points(same, latents[b : e + 1]))
            for b, e in zip(begins, data.ends)
        ]
        every = np.concatenate(points)
        obs = data.observations[every]
        offsets, found = [0], []
        for a in range(0, len(every), 256):
            x = obs[a : a + 256]
            alike = success(x[:, None], obs[None]) & success(obs[None], x[:, None])
            for line in alike:
                hits = every[np.flatnonzero(line)]
                found.append(hits)
                offsets.append(offsets[-1] + len(hits))
        alike = (np.array(offsets), np.concatenate(found))
        usable = np.flatnonzero([len(p) >= 2 for p in points])
        return cls(points, begins, data.ends.copy(), alike, every, usable)

    @property
    def key_count(self) -> int:
        return len(self.every)

    def _past(self, episode: int, now: int) -> np.ndarray:
        """The last `PAST` key points at or before `now` (-1 where absent)."""
        rows = self.points[episode]
        before = rows[rows <= now][-PAST:]
        return np.concatenate((np.full(PAST - len(before), -1), before))

    def _episode(self, row: int) -> int:
        return int(np.searchsorted(self.ends, row))

    def matching(self, row: int) -> np.ndarray:
        """Key points the success test cannot tell from the key point `row`."""
        place = int(np.searchsorted(self.every, row))
        offsets, found = self.alike
        return found[offsets[place] : offsets[place + 1]]

    def reached(self, episode: int, now: int, goal: int, horizon: int) -> int:
        """The first key point of `episode` after `now`, within `horizon` steps, that
        is alike the key point `goal`; -1 if none."""
        found = self.matching(goal)
        low = np.searchsorted(found, now, side="right")
        last = min(now + horizon, int(self.ends[episode]))
        if low < len(found) and found[low] <= last:
            return int(found[low])
        return -1

    def _start(self, rng):
        """A demonstration and a current row in it, before its last key point."""
        e = int(rng.choice(self.usable))
        return e, int(rng.integers(self.begins[e], self.points[e][-1]))

    def reach_samples(self, count: int, seed: int, limit: int) -> dict:
        """The current row, a goal key point (half a later key point of the same
        demonstration, half any) and whether the demonstration reaches it within the
        limit."""
        rng = np.random.default_rng([seed, 30])
        out = {k: [] for k in ("now", "goal", "label")}
        while len(out["now"]) < count:
            e, t = self._start(rng)
            rows = self.points[e]
            later = rows[rows > t]
            if rng.random() < 0.5:
                goal = int(rng.choice(later))
            else:
                goal = int(self.every[rng.integers(len(self.every))])
            out["now"].append(t)
            out["goal"].append(goal)
            out["label"].append(self.reached(e, t, goal, limit) >= 0)
        return {k: np.array(v) for k, v in out.items()}

    def _candidates(self, episode, low, high) -> np.ndarray:
        """Key points of `episode` in (low, high)."""
        rows = self.points[episode]
        return rows[(rows > low) & (rows < high)]

    def _chain_goal(self, rng, e: int, t: int, limit: int) -> int:
        """0.5 a later key point within the limit, 0.25 a match of one in another
        demonstration, 0.25 any key point."""
        rows = self.points[e]
        later = rows[(rows > t) & (rows <= t + limit)]
        r = rng.random()
        if r < 0.75 and len(later):
            goal = int(rng.choice(later))
            if r >= 0.5:
                other = self.matching(goal)
                other = other[np.searchsorted(self.ends, other) != e]
                goal = int(rng.choice(other)) if len(other) else goal
            return goal
        return int(self.every[rng.integers(len(self.every))])

    def _keep(self, reach, starts, goals, candidates):
        """Per sample, the candidates (lists of rows, in order) whose P(., goal) sets
        a new maximum from the start on."""
        width = max([len(c) for c in candidates] + [1])
        rows = np.full((len(candidates), width), -1)
        for i, c in enumerate(candidates):
            rows[i, : len(c)] = c
        present = rows >= 0
        p = np.full(rows.shape, -np.inf)
        if present.any():
            p[present] = reach(
                rows[present], np.broadcast_to(goals[:, None], rows.shape)[present]
            )
        start = reach(starts, goals)
        kept = raises(start, p) & present
        return [row[k] for row, k in zip(rows, kept)]

    def observed(self, count: int, seed: int, reach, limit: int) -> dict:
        """Samples along one demonstration: the current row, its history, the goal,
        where it is reached (-1: not within the limit) and the chain toward it (-1
        padded to `CHAIN`, at most `CHAIN` - 1 points)."""
        rng = np.random.default_rng([seed, 32])
        out = {k: [] for k in ("now", "past", "chain", "goal", "end", "took")}
        while len(out["now"]) < count:
            todo = min(4 * (count - len(out["now"])), 200_000)
            base = []
            for _ in range(todo):
                e, t = self._start(rng)
                goal = self._chain_goal(rng, e, t, limit)
                end = self.reached(e, t, goal, limit)
                high = end if end >= 0 else min(t + limit, int(self.ends[e])) + 1
                base.append((e, t, goal, end, self._candidates(e, t, high)))
            kept = self._keep(
                reach,
                np.array([b[1] for b in base]),
                np.array([b[2] for b in base]),
                [b[4] for b in base],
            )
            for (e, t, goal, end, _), chain in zip(base, kept):
                if len(chain) > CHAIN - 1 or len(out["now"]) >= count:
                    continue
                out["now"].append(t)
                out["past"].append(self._past(e, t))
                out["chain"].append(_pad(chain))
                out["goal"].append(goal)
                out["end"].append(end)
                out["took"].append(end - t if end >= 0 else -1)
        return {k: np.array(v) for k, v in out.items()}

    def joined(self, count: int, seed: int, reach, limit: int) -> dict:
        """Samples along two demonstrations: the first up to a joint key point, the
        other on from a key point alike it to a goal it reaches. The chain is taken
        over both, the joint kept only if it raises P(., goal). Also the two parts:
        the first part (`head`), the rest from the joint (`rest`, with the history at
        the joint) and the steps the first part took (`first`)."""
        rng = np.random.default_rng([seed, 33])
        keys = (
            "now", "past", "chain", "goal", "end", "took",
            "head", "joint", "rest", "rest_past", "first",
        )  # fmt: skip
        out = {k: [] for k in keys}
        tries = 0
        while len(out["now"]) < count and tries < 50:
            tries += 1
            base = []
            for _ in range(min(4 * (count - len(out["now"])), 200_000)):
                e, t = self._start(rng)
                rows = self.points[e]
                after = rows[(rows > t) & (rows < self.ends[e])]
                if not len(after):
                    continue
                joint = int(rng.choice(after))
                other = self.matching(joint)
                other = other[np.searchsorted(self.ends, other) != e]
                if not len(other):
                    continue
                q = int(rng.choice(other))
                y = self._episode(q)
                ahead = self.points[y]
                ahead = ahead[(ahead > q) & (ahead <= q + limit)]
                if not len(ahead):
                    continue
                goal = int(rng.choice(ahead))
                if rng.random() < 0.3:
                    alike = self.matching(goal)
                    goal = int(rng.choice(alike))
                end = self.reached(y, q, goal, limit)
                if end < 0 or joint in self.matching(goal):
                    continue  # never reached, or already reached at the joint
                head = self._candidates(e, t, joint + 1)
                rest = self._candidates(y, q, end)
                base.append((e, t, joint, q, goal, end, head, rest))
            if not base:
                continue
            kept = self._keep(
                reach,
                np.array([b[1] for b in base]),
                np.array([b[4] for b in base]),
                [np.concatenate((b[6], b[7])) for b in base],
            )
            for (e, t, joint, q, goal, end, head, rest), chain in zip(base, kept):
                if len(chain) > CHAIN - 1 or joint not in chain:
                    continue
                if len(out["now"]) >= count:
                    break
                place = int(np.flatnonzero(chain == joint)[0])
                first = joint - t
                out["now"].append(t)
                out["past"].append(self._past(e, t))
                out["chain"].append(_pad(chain))
                out["goal"].append(goal)
                out["end"].append(end)
                out["took"].append(first + end - q)
                out["head"].append(_pad(chain[:place]))
                out["joint"].append(joint)
                out["rest"].append(_pad(chain[place + 1 :]))
                out["rest_past"].append(self._past(e, joint))
                out["first"].append(first)
        return {k: np.array(v) for k, v in out.items()}


def _pad(chain) -> np.ndarray:
    chain = np.asarray(chain, int)
    return np.concatenate((chain, np.full(CHAIN - len(chain), -1)))


def completion_rows(samples: dict) -> dict:
    """Completion targets from chain samples that reach their goal: the chain's
    points, then where the goal is reached, repeated to `CHAIN` slots."""
    hit = samples["end"] >= 0
    chain, end = samples["chain"][hit], samples["end"][hit]
    length = (chain >= 0).sum(1) + 1
    slots = np.where(chain >= 0, chain, end[:, None])
    return {
        "now": samples["now"][hit],
        "past": samples["past"][hit],
        "chain": slots,
        "length": length,
        "goal": samples["goal"][hit],
        "took": samples["took"][hit],
    }


def value_rows(samples: dict, seed: int, limit: int) -> dict:
    """Value samples: a budget for each chain sample, uniform up to the limit whether
    or not the goal is reached, and whether the goal is reached within it. The budget
    is drawn the same way for every sample, so it carries no hint of the label (a
    budget spread around the time taken and clipped at the limit made budget = limit
    almost always a success, and the planner's first decision asks at the limit)."""
    rng = np.random.default_rng([seed, 34])
    hit = samples["end"] >= 0
    budget = rng.integers(1, limit + 1, len(hit)).astype(int)
    out = dict(samples)
    out["budget"] = budget
    out["label"] = hit & (samples["took"] <= budget)
    if "first" in samples:
        out["rest_budget"] = budget - samples["first"]
    return out


@dataclass(frozen=True)
class ChainConfig:
    width: int = 256
    heads: int = 4
    depth: int = 6
    batch_size: int = 512
    learning_rate: float = 3e-4
    reach_updates: int = 30_000
    completion_updates: int = 60_000
    value_updates: int = 60_000
    improve_updates: int = 10_000
    improve_candidates: int = 16
    samples: int = 2_000_000
    """Training samples drawn for each model."""


def _encoder(width: int, heads: int, depth: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class _Context(nn.Module):
    """Tokens of the history (masked where absent), the current state and the goal."""

    def __init__(self, latent_size: int, width: int):
        super().__init__()
        self.embed = nn.Linear(latent_size, width)
        self.kind = nn.Parameter(torch.randn(3, width) * 0.02)
        self.place = nn.Parameter(torch.randn(PAST, width) * 0.02)

    def forward(self, past, present, current, goal):
        tokens = torch.cat(
            (
                self.embed(past) + self.kind[0] + self.place,
                (self.embed(current) + self.kind[1])[:, None],
                (self.embed(goal) + self.kind[2])[:, None],
            ),
            1,
        )
        absent = torch.cat((~present, present.new_zeros(len(present), 2)), 1)
        return tokens, absent


class ChainVelocity(nn.Module):
    """Flow velocity of all chain slots, given slots marked `given`."""

    def __init__(self, latent_size: int, config: ChainConfig):
        super().__init__()
        width = config.width
        self.width = width
        self.context = _Context(latent_size, width)
        self.slot = nn.Linear(latent_size, width)
        self.place = nn.Parameter(torch.randn(CHAIN, width) * 0.02)
        self.given = nn.Parameter(torch.randn(2, width) * 0.02)
        self.time = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.body = _encoder(width, config.heads, config.depth)
        self.out = nn.Linear(width, latent_size)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, slots, time, given, past, present, current, goal):
        context, absent = self.context(past, present, current, goal)
        tokens = (
            self.slot(slots)
            + self.place
            + self.given[given.long()]
            + self.time(sinusoid(time, self.width))[:, None]
        )
        mask = torch.cat((given.new_zeros(given.shape), absent), 1)
        hidden = self.body(torch.cat((tokens, context), 1), src_key_padding_mask=mask)
        return self.out(hidden[:, :CHAIN])


class ChainValueNet(nn.Module):
    """Logit of reaching the goal within the budget along the given chain."""

    def __init__(self, latent_size: int, config: ChainConfig):
        super().__init__()
        width = config.width
        self.width = width
        self.context = _Context(latent_size, width)
        self.slot = nn.Linear(latent_size, width)
        self.place = nn.Parameter(torch.randn(CHAIN, width) * 0.02)
        self.summary = nn.Parameter(torch.randn(width) * 0.02)
        self.budget = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.body = _encoder(width, config.heads, config.depth)
        self.out = nn.Linear(width, 1)

    def forward(self, chain, kept, past, present, current, goal, budget):
        context, absent = self.context(past, present, current, goal)
        first = (self.summary + self.budget(sinusoid(budget, self.width)))[:, None]
        tokens = torch.cat((first, self.slot(chain) + self.place, context), 1)
        mask = torch.cat((kept.new_zeros(len(kept), 1), ~kept, absent), 1)
        return self.out(self.body(tokens, src_key_padding_mask=mask)[:, 0])[:, 0]


class ReachNet(nn.Module):
    """Logit of reaching the goal from the state within the action limit."""

    def __init__(self, latent_size: int, width: int = 512):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(3 * latent_size, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )

    def forward(self, state, goal):
        return self.body(torch.cat((state, goal, goal - state), -1))[:, 0]


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class _Latents:
    """Normalized abstract latents of the archive rows, on the training device; row -1
    reads as zeros."""

    def __init__(self, latents: np.ndarray, mean, scale, device):
        normal = (latents - mean) / scale
        normal = np.concatenate((normal, np.zeros((1, normal.shape[1]))), 0)
        self.table = torch.as_tensor(normal, dtype=torch.float32, device=device)

    def __call__(self, rows) -> torch.Tensor:
        return self.table[torch.as_tensor(rows, device=self.table.device)]


def _given(rng, length: np.ndarray) -> np.ndarray:
    """Slots given to the flow: in half the samples, each slot before the goal with
    probability 0.3."""
    given = rng.random((len(length), CHAIN)) < 0.3
    given &= np.arange(CHAIN)[None] < (length - 1)[:, None]
    given &= (rng.random(len(length)) < 0.5)[:, None]
    return given


class KeyChainModels:
    """The reach network, the chain completion and the chain value, with the latent
    normalization."""

    def __init__(self, reach, velocity, value, mean, scale, config: ChainConfig):
        self.reach, self.velocity, self.value = (
            reach.eval(),
            velocity.eval(),
            value.eval(),
        )
        self.mean, self.scale, self.config = mean, scale, config

    @torch.no_grad()
    def reach_probability(self, states, goals) -> np.ndarray:
        """P(state, goal) for latents [n, D] each."""
        out = []
        for a in range(0, len(states), 65_536):
            logit = self.reach(
                self._norm(states[a : a + 65_536]), self._norm(goals[a : a + 65_536])
            )
            out.append(torch.sigmoid(logit).numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def _norm(self, z):
        return torch.as_tensor(
            (np.asarray(z) - self.mean) / self.scale, dtype=torch.float32
        )

    def _context(self, past: list[np.ndarray], current, goal, count: int):
        rows = np.zeros((PAST, len(self.mean)), np.float32)
        present = np.zeros(PAST, bool)
        past = past[-PAST:]
        if past:
            rows[PAST - len(past) :] = np.stack(past)
            present[PAST - len(past) :] = True
        p = self._norm(rows)
        p = torch.where(torch.as_tensor(present)[:, None], p, torch.zeros_like(p))
        return (
            p[None].repeat(count, 1, 1),
            torch.as_tensor(present)[None].repeat(count, 1),
            self._norm(current)[None].repeat(count, 1),
            self._norm(goal)[None].repeat(count, 1),
        )

    @torch.no_grad()
    def propose(self, past, current, goal, count: int, seed: int, given=None, steps=16):
        """`count` chains [count, CHAIN, D] in the latent; `given` (slot -> latent)
        holds slots fixed."""
        context = self._context(past, current, goal, count)
        generator = torch.Generator().manual_seed(int(seed))
        x = torch.randn((count, CHAIN, len(self.mean)), generator=generator)
        mask = torch.zeros((count, CHAIN), dtype=torch.bool)
        fixed = torch.zeros_like(x)
        for slot, latent in (given or {}).items():
            mask[:, slot] = True
            fixed[:, slot] = self._norm(latent)
        for i in range(steps):
            x = torch.where(mask[..., None], fixed, x)
            time = torch.full((count,), i / steps)
            x = x + self.velocity(x, time, mask, *context) / steps
        x = torch.where(mask[..., None], fixed, x)
        return x.numpy() * self.scale + self.mean

    @torch.no_grad()
    def score(self, past, current, goal, chains: list[np.ndarray], budget: float):
        """Probability of reaching the goal within `budget` (a share of the limit)
        along each chain (each [n, D], n <= CHAIN; empty: straight to the goal)."""
        count = len(chains)
        context = self._context(past, current, goal, count)
        slots = np.zeros((count, CHAIN, len(self.mean)), np.float32)
        kept = np.zeros((count, CHAIN), bool)
        for i, chain in enumerate(chains):
            n = min(len(chain), CHAIN)
            if n:
                slots[i, :n] = (np.asarray(chain[:n]) - self.mean) / self.scale
                kept[i, :n] = True
        logit = self.value(
            torch.as_tensor(slots),
            torch.as_tensor(kept),
            *context,
            torch.full((count,), float(budget)),
        )
        return torch.sigmoid(logit).numpy()

    def save(self, path: Path, extra: dict | None = None) -> None:
        save_weights(
            path,
            {
                "reach": weights(self.reach),
                "velocity": weights(self.velocity),
                "value": weights(self.value),
                "mean": self.mean,
                "scale": self.scale,
                "config": asdict(self.config),
                **(extra or {}),
            },
        )

    @classmethod
    def load(cls, path: Path) -> "KeyChainModels":
        from worth_reaching.models.training import restore_weights

        v = load_weights(path)
        config = ChainConfig(
            **{k: np.asarray(x).item() for k, x in v["config"].items()}
        )
        size = len(v["mean"])
        reach = restore_weights(ReachNet(size), v["reach"])
        velocity = restore_weights(ChainVelocity(size, config), v["velocity"])
        value = restore_weights(ChainValueNet(size, config), v["value"])
        return cls(reach, velocity, value, v["mean"], v["scale"], config)


def _train(model, loss_of, updates: int, learning_rate: float, log=None, check=None):
    """`check()` gives the validation loss; the weights at its lowest are kept."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, learning_rate, total_steps=updates, pct_start=0.05
    )
    best, kept = float("inf"), None
    model.train()
    for step in range(updates):
        loss = loss_of(step)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % 2000 == 0 or step == updates - 1:
            held = None
            if check is not None:
                model.eval()
                with torch.no_grad():
                    held = float(check())
                model.train()
                if held < best:
                    best = held
                    kept = {
                        k: v.detach().clone() for k, v in model.state_dict().items()
                    }
            if log is not None:
                log(step, float(loss.detach()), held)
    if kept is not None:
        model.load_state_dict(kept)
    return model.eval()


def _flow_loss(velocity, target, given, context, rng, device):
    """Flow-matching loss of the slots not given, toward `target` [n, CHAIN, D]."""
    noise = torch.randn(
        target.shape,
        device=device,
        generator=torch.Generator(device=device).manual_seed(int(rng.integers(2**31))),
    )
    time = torch.as_tensor(rng.random(len(target)), dtype=torch.float32, device=device)
    noisy = noise + time[:, None, None] * (target - noise)
    noisy = torch.where(given[..., None], target, noisy)
    predicted = velocity(noisy, time, given, *context)
    error = (predicted - (target - noise)).square().mean(-1)
    free = (~given).float()
    return (error * free).sum() / free.sum().clamp_min(1)


@torch.no_grad()
def _fill(velocity, target, given, context, generator, steps: int = 16):
    """Slots not given, filled by the flow; given slots stay as in `target`."""
    x = torch.randn(target.shape, generator=generator, device=target.device)
    for i in range(steps):
        x = torch.where(given[..., None], target, x)
        time = torch.full((len(x),), i / steps, device=target.device)
        x = x + velocity(x, time, given, *context) / steps
    return torch.where(given[..., None], target, x)


def _concat(*parts: dict) -> dict:
    keys = set.intersection(*(set(p) for p in parts))
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def _chain_stats(name, samples, log):
    if log is None or not len(samples["now"]):
        return
    hit = samples["end"] >= 0
    points = (samples["chain"] >= 0).sum(1)
    log(
        f"chains, {name}: {len(hit)} samples, goal reached {hit.mean():.2f}, "
        f"points per reaching chain {points[hit].mean() if hit.any() else 0:.2f}, "
        f"empty {(points[hit] == 0).mean() if hit.any() else 0:.2f}",
    )


def fit_key_chains(
    chains: Chains,
    latents: np.ndarray,
    limit: int,
    config: ChainConfig,
    seed: int,
    log=None,
    held: tuple | None = None,
) -> KeyChainModels:
    """Train the reach network, the chain completion and the chain value on the
    demonstrations, then fine-tune the completion toward the fills the value rates
    highest; `latents` are the abstract encodings of the archive rows. `held`
    (chains, latents of the validation demonstrations) picks the update kept."""
    device = _device()
    torch.manual_seed(int(seed))
    mean, scale = latents.mean(0), latents.std(0) + 1e-6
    table = _Latents(latents, mean, scale, device)
    size = latents.shape[1]
    batch = config.batch_size
    if held is not None:
        held_chains, held_latents = held
        held_table = _Latents(held_latents, mean, scale, device)

    # 1. P(s, g), from whole demonstrations.
    reach = ReachNet(size).to(device)
    r = chains.reach_samples(config.samples, seed, limit)
    reach_labels = torch.as_tensor(r["label"], dtype=torch.float32, device=device)

    def reach_loss(step):
        rng = np.random.default_rng([seed, 40, step])
        i = rng.integers(len(r["now"]), size=4 * batch)
        return nn.functional.binary_cross_entropy_with_logits(
            reach(table(r["now"][i]), table(r["goal"][i])), reach_labels[i]
        )

    reach_check = None
    if held is not None:
        hr = held_chains.reach_samples(20_000, seed + 1, limit)
        hr_labels = torch.as_tensor(hr["label"], dtype=torch.float32, device=device)

        def reach_check():
            return nn.functional.binary_cross_entropy_with_logits(
                reach(held_table(hr["now"]), held_table(hr["goal"])), hr_labels
            )

    reach = _train(
        reach,
        reach_loss,
        config.reach_updates,
        1e-3,
        None if log is None else lambda s, x, h: log("reach", s, x, h),
        reach_check,
    )

    def reach_of(tab):
        @torch.no_grad()
        def probability(states, goals):
            out = []
            for a in range(0, len(states), 65_536):
                s = slice(a, a + 65_536)
                out.append(torch.sigmoid(reach(tab(states[s]), tab(goals[s]))).cpu())
            return torch.cat(out).numpy() if out else np.zeros(0)

        return probability

    # 2. Goal-conditioned chains.
    observed = chains.observed(config.samples, seed, reach_of(table), limit)
    joined = chains.joined(config.samples // 2, seed, reach_of(table), limit)
    _chain_stats("observed", observed, log)
    _chain_stats("joined", joined, log)
    c = completion_rows(observed)
    if len(joined["now"]):
        c = _concat(c, completion_rows(joined))
    if held is not None:
        held_observed = held_chains.observed(
            20_000, seed + 1, reach_of(held_table), limit
        )
        _chain_stats("validation", held_observed, log)
        hc = completion_rows(held_observed)

    def context_of(tab, rows, i):
        past = rows["past"][i]
        return (
            tab(past),
            torch.as_tensor(past >= 0, device=device),
            tab(rows["now"][i]),
            tab(rows["goal"][i]),
        )

    def imitation(tab, rows, i, rng):
        given = torch.as_tensor(_given(rng, rows["length"][i]), device=device)
        return _flow_loss(
            velocity,
            tab(rows["chain"][i]),
            given,
            context_of(tab, rows, i),
            rng,
            device,
        )

    # 3. The completion, imitating the chains.
    velocity = ChainVelocity(size, config).to(device)

    def completion_loss(step):
        rng = np.random.default_rng([seed, 41, step])
        return imitation(table, c, rng.integers(len(c["now"]), size=batch), rng)

    completion_check = None
    if held is not None:

        def completion_check():
            rng = np.random.default_rng([seed, 43])
            n = len(hc["now"])
            return torch.stack(
                [
                    imitation(held_table, hc, np.arange(a, min(a + 2000, n)), rng)
                    for a in range(0, n, 2000)
                ]
            ).mean()

    velocity = _train(
        velocity,
        completion_loss,
        config.completion_updates,
        config.learning_rate,
        None if log is None else lambda s, x, h: log("completion", s, x, h),
        completion_check,
    )

    # 4. The chain value.
    v = value_rows(observed, seed, limit)
    w = value_rows(joined, seed + 7, limit) if len(joined["now"]) else None
    value = ChainValueNet(size, config).to(device)
    labels = torch.as_tensor(v["label"], dtype=torch.float32, device=device)

    def logit_of(tab, now, past, chain, goal, budget):
        return value(
            tab(chain),
            torch.as_tensor(chain >= 0, device=device),
            tab(past),
            torch.as_tensor(past >= 0, device=device),
            tab(now),
            tab(goal),
            torch.as_tensor(budget / limit, dtype=torch.float32, device=device),
        )

    warm = config.value_updates // 10

    def value_loss(step):
        rng = np.random.default_rng([seed, 42, step])
        i = rng.integers(len(v["now"]), size=batch)
        seen = nn.functional.binary_cross_entropy_with_logits(
            logit_of(
                table, v["now"][i], v["past"][i], v["chain"][i], v["goal"][i],
                v["budget"][i],
            ),
            labels[i],
        )  # fmt: skip
        if step < warm or w is None:
            return seen
        j = rng.integers(len(w["now"]), size=batch)
        with torch.no_grad():
            first = torch.sigmoid(
                logit_of(
                    table, w["now"][j], w["past"][j], w["head"][j], w["joint"][j],
                    w["budget"][j],
                )
            )  # fmt: skip
            rest = torch.sigmoid(
                logit_of(
                    table, w["joint"][j], w["rest_past"][j], w["rest"][j],
                    w["goal"][j], np.maximum(w["rest_budget"][j], 1),
                )
            )  # fmt: skip
            target = first * rest
            target = target * torch.as_tensor(w["rest_budget"][j] >= 1, device=device)
        stitched = nn.functional.binary_cross_entropy_with_logits(
            logit_of(
                table, w["now"][j], w["past"][j], w["chain"][j], w["goal"][j],
                w["budget"][j],
            ),
            target,
        )  # fmt: skip
        return 0.5 * (seen + stitched)

    value_check = None
    if held is not None:
        hv = value_rows(held_observed, seed + 1, limit)
        held_labels = torch.as_tensor(hv["label"], dtype=torch.float32, device=device)

        def value_check():
            n = len(hv["now"])
            out = []
            for a in range(0, n, 4000):
                i = np.arange(a, min(a + 4000, n))
                out.append(
                    nn.functional.binary_cross_entropy_with_logits(
                        logit_of(
                            held_table, hv["now"][i], hv["past"][i], hv["chain"][i],
                            hv["goal"][i], hv["budget"][i],
                        ),
                        held_labels[i],
                    )
                )  # fmt: skip
            return torch.stack(out).mean()

    value = _train(
        value,
        value_loss,
        config.value_updates,
        config.learning_rate,
        None if log is None else lambda s, x, h: log("value", s, x, h),
        value_check,
    )

    # 5. The completion, filling masked slots with what the value rates highest.
    maskable = np.flatnonzero(c["length"] >= 2)
    count = config.improve_candidates
    small = max(batch // 4, 1)
    places = torch.arange(CHAIN, device=device)

    def improve_loss(step):
        rng = np.random.default_rng([seed, 44, step])
        i = rng.choice(maskable, size=small)
        length = c["length"][i]
        masked = rng.random((small, CHAIN)) < 0.5
        masked &= np.arange(CHAIN)[None] < (length - 1)[:, None]
        none = ~masked.any(1)
        masked[none, rng.integers(0, length[none] - 1)] = True
        given = torch.as_tensor(~masked, device=device)
        target = table(c["chain"][i])
        context = context_of(table, c, i)
        many = lambda x: x.repeat_interleave(count + 1, 0)  # noqa: E731
        generator = torch.Generator(device=device).manual_seed(int(rng.integers(2**31)))
        fills = _fill(
            velocity,
            target.repeat_interleave(count, 0),
            given.repeat_interleave(count, 0),
            tuple(x.repeat_interleave(count, 0) for x in context),
            generator,
        ).view(small, count, CHAIN, size)
        options = torch.cat((fills, target[:, None]), 1)
        kept = places[None] < torch.as_tensor(length - 1, device=device)[:, None]
        budget = torch.as_tensor(
            np.maximum(c["took"][i], 1) / limit, dtype=torch.float32, device=device
        )
        with torch.no_grad():
            scores = value(
                options.view(-1, CHAIN, size),
                many(kept),
                many(context[0]),
                many(context[1]),
                many(context[2]),
                many(context[3]),
                many(budget),
            ).view(small, count + 1)
        best = options[torch.arange(small, device=device), scores.argmax(1)]
        aimed = _flow_loss(velocity, best, given, context, rng, device)
        j = rng.integers(len(c["now"]), size=small)
        return 0.5 * (aimed + imitation(table, c, j, rng))

    if config.improve_updates > 0 and len(maskable):
        velocity = _train(
            velocity,
            improve_loss,
            config.improve_updates,
            config.learning_rate / 3,
            None if log is None else lambda s, x, h: log("improve", s, x, h),
        )
    return KeyChainModels(reach.cpu(), velocity.cpu(), value.cpu(), mean, scale, config)
