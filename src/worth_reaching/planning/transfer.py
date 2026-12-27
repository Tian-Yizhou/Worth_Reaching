"""Retrieve local changes from play and compose them in a new context."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from worth_reaching.data.play import SLOTS
from worth_reaching.models.continuous_completion import FrozenEncoder
from worth_reaching.models.training import stream_seed, tensor
from worth_reaching.models.trajectory_jepa import Plan, TrajectoryJEPA
from worth_reaching.models.transformer import TokenEncoder
from worth_reaching.planning.route import Route


def segments(
    ends: np.ndarray, changes: np.ndarray, limit: int
) -> tuple[np.ndarray, ...]:
    """Index ordered pairs of settled points, including episode boundaries."""
    if limit < 1 or not len(ends) or len(changes) != ends[-1] + 1:
        raise ValueError("invalid training archive or change index")
    points = np.unique(np.r_[0, ends[:-1] + 1, ends, changes])
    if points[0] != 0 or points[-1] != ends[-1]:
        raise ValueError("change outside archive")
    episodes = np.searchsorted(ends, points)
    stop = np.minimum(
        np.searchsorted(points, points + limit, side="right"),
        np.searchsorted(points, ends[episodes], side="right"),
    )
    counts = stop - np.arange(len(points)) - 1
    start = np.repeat(np.arange(len(points)), counts)
    end = (
        start + 1 + np.arange(len(start)) - np.repeat(counts.cumsum() - counts, counts)
    )
    if not len(start):
        raise ValueError("no training segments within budget")
    return points, episodes, start, end


@dataclass
class Proposals:
    plans: dict[str, Plan]
    # Each entry records the token, training episode and absolute archive rows.
    sources: list[list[tuple[int, int, int, int]]]


class ChangeBank:
    """A fixed reference panel isolates how each token affects the JEPA code."""

    @torch.no_grad()
    def __init__(
        self,
        encoder: FrozenEncoder,
        observations: np.ndarray,
        ends: np.ndarray,
        changes: np.ndarray,
        limit: int,
        *,
        seed: int,
        contexts: int = 4,
        readout: str = "predictive",
    ):
        net = encoder.codec.encoder
        if not isinstance(net, TokenEncoder) or contexts < 1:
            raise ValueError("expected a token encoder and a nonempty reference panel")
        if readout not in ("predictive", "reach"):
            raise ValueError("unknown transfer readout")
        d = net.reach_slots * net.out.shape[-1]
        if not d and readout == "reach":
            raise ValueError("checkpoint has no reach slots")
        self.readout = slice(d, None) if readout == "predictive" else slice(d)
        self.encoder = encoder
        self.net = net.eval()
        self.points, self.episodes, self.start, self.end = segments(
            ends, changes, limit
        )
        self.tokens = self.embed(observations[self.points])
        rng = np.random.default_rng(seed)
        self.panel = rng.choice(
            len(self.points), min(contexts, len(self.points)), replace=False
        )
        self.keys = torch.cat([self.effects(x) for x in self.tokens.split(512)])
        # Partition by the largest observed effect. Within a group, penalize
        # examples in which the rest of the scene also changed.
        movement = (
            (self.keys[self.end] - self.keys[self.start]).square().sum(-1).numpy()
        )
        primary = movement.argmax(1)
        self.indices = [
            np.flatnonzero((primary == i) & (movement[:, i] > 0))
            for i in range(self.tokens.shape[1])
        ]
        self.collateral = movement.sum(1) - movement.max(1)

    @torch.no_grad()
    def embed(self, obs: np.ndarray) -> Tensor:
        x = tensor((obs - self.encoder.mean) / self.encoder.scale)
        features, kinds, mask = self.net.tokenizer(x)
        if not mask.all() or not torch.equal(kinds, kinds[:1].expand_as(kinds)):
            raise ValueError("change transfer requires fixed aligned public tokens")
        return self.net.embed(features, kinds)

    def encode(self, tokens: Tensor) -> Tensor:
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return self.net.encode_tokens(tokens, mask)

    @torch.no_grad()
    def effects(self, tokens: Tensor) -> Tensor:
        """Evaluate a token in the same training backgrounds for all queries."""
        n, k, w = tokens.shape
        base = self.tokens[self.panel]
        slot = torch.eye(k, dtype=torch.bool)[None, :, None, :, None]
        mixed = torch.where(slot, tokens[:, None, None], base[None, None])
        z = self.encode(mixed.reshape(-1, k, w))
        return z[:, self.readout].reshape(n, k, -1)

    def retrieve(
        self, pair: Tensor, count: int
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """Rank segments per token. Return query effect sizes and library indices."""
        if count < 1 or len(pair) != 2:
            raise ValueError("expected a start, a goal and a positive retrieval count")
        a, g = self.effects(pair)
        weights = (a - g).square().sum(-1).numpy()
        left = (self.keys - a).square().sum(-1).numpy()
        right = (self.keys - g).square().sum(-1).numpy()
        ranks = {}
        for i, ix in enumerate(self.indices):
            if not len(ix) or weights[i] == 0:
                continue
            cost = (
                left[self.start[ix], i] + right[self.end[ix], i] + self.collateral[ix]
            )
            ranks[i] = ix[np.argsort(cost, kind="stable")[:count]]
        return weights, ranks

    @torch.no_grad()
    def propose(
        self,
        model: TrajectoryJEPA,
        history: list[tuple[np.ndarray, np.ndarray]],
        current: np.ndarray,
        goal: np.ndarray,
        remaining: float,
        *,
        seed: int,
        prefix: tuple = (),
        suffix: tuple = (),
    ) -> Proposals:
        """Public observations for current, goal, anchors and pre-action history."""
        room = SLOTS - len(prefix) - len(suffix)
        if room < 0 or not 0 < remaining <= 1:
            raise ValueError("invalid gap or remaining budget")
        tokens = self.embed(np.stack([current, goal, *prefix, *suffix]))
        z = self.encode(tokens).numpy()
        h = []
        if history:
            observations, actions = zip(*history)
            h = list(
                zip(self.encoder.encode_observations(np.stack(observations)), actions)
            )
        args = (h, z[0], z[1], remaining)
        left = tuple(z[2 : 2 + len(prefix)])
        right = tuple(z[2 + len(prefix) :])
        reference = model.plan(*args, seed=seed, prefix=left, suffix=right, draws=1)
        alternatives = {k: [(*left, *right)] for k in ("copy", "transfer", "hybrid")}
        sources = [[]]
        if room:
            initial = tokens[1 + len(prefix)] if prefix else tokens[0]
            target = tokens[2 + len(prefix)] if suffix else tokens[1]
            weights, ranks = self.retrieve(torch.stack([initial, target]), 64)
            rng = np.random.default_rng(stream_seed(seed, 1))
            slots = np.array(list(ranks), dtype=int)
            # Vary order and donor rank, while preferring large changes.
            for j in range(room):
                order = slots[
                    np.argsort(rng.exponential(size=len(slots)) / weights[slots])
                ]
                depth = 1 + j % max(1, min(len(order), room))
                used = set()
                provenance = []
                state = initial.clone()
                copied = []
                transplanted = []
                for slot in order:
                    options = [
                        u
                        for u in ranks[slot]
                        if self.episodes[self.start[u]] not in used
                    ]
                    if not options:
                        continue
                    u = options[(j // max(1, len(order))) % len(options)]
                    src, dst = self.start[u], self.end[u]
                    ep = int(self.episodes[src])
                    used.add(ep)
                    provenance.append(
                        (int(slot), ep, int(self.points[src]), int(self.points[dst]))
                    )
                    state[slot] = self.tokens[dst, slot]
                    copied.append(self.tokens[dst])
                    transplanted.append(state.clone())
                    if len(used) == depth:
                        break
                if not provenance:
                    break
                sources.append(provenance)
                raw, local = (
                    self.encode(torch.stack(copied + transplanted))
                    .numpy()
                    .reshape(2, len(used), -1)
                )
                alternatives["copy"].append((*left, *raw, *right))
                alternatives["transfer"].append((*left, *local, *right))
                # Fill one gap before or between transferred anchors. Keep
                # every existing anchor, including any user-specified suffix.
                hybrid = alternatives["transfer"][-1]
                if len(local) < room:
                    cut = int(rng.integers(len(local)))
                    refill = model.plan(
                        *args,
                        seed=stream_seed(seed, 2, j),
                        prefix=(*left, *local[:cut]),
                        suffix=(*local[cut:], *right),
                        draws=1,
                    )
                    hybrid = refill.routes[1].intermediates
                alternatives["hybrid"].append(hybrid)
        plans = {"completion": reference}
        for name, seq in alternatives.items():
            plans[name] = Plan([Route(z[1], r) for r in seq], model.score(*args, seq))
        return Proposals(plans, sources)
