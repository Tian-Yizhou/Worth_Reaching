"""Is a state still the same as an anchor, for success? Learned from demonstrations.

A small network on two abstract latents, trained on pairs of states 1-250 actions apart
in one demonstration (nine in ten) and of states from anywhere (one in ten): does `s`
pass the task's success test with `a` as the goal. The boundary is the network's own:
more likely the same than not.

A key change is where a demonstration stops being the same as its anchor and the new
state rests: how long states last is fitted as two kinds, passing and resting.

Hand-set: the 1-250 action spacing and the nine-in-ten share of pairs, the network's
size, and its 4000 updates.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from worth_reaching.adapters.base import TaskAdapter

NEAR, NEAR_SHARE = 250, 0.9
"""Pairs within one demonstration are at most this many actions apart, this share."""


def same_net(latent_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(2 * latent_size, 256),
        nn.GELU(),
        nn.LayerNorm(256),
        nn.Linear(256, 256),
        nn.GELU(),
        nn.LayerNorm(256),
        nn.Linear(256, 1),
    )


def same_pairs(
    latents: np.ndarray, data, success, count: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inputs and labels of `count` pairs: `latents` are the abstract encodings of the
    rows of `data`; the label is `success(observation b, goal a)`."""
    raw, rng = data.observations, np.random.default_rng([seed, 11])
    a = rng.integers(0, len(raw), count)
    last = data.ends[np.searchsorted(data.ends, a)]  # the last row of a's episode
    b = np.where(
        rng.random(count) < NEAR_SHARE,
        np.minimum(a + rng.integers(1, NEAR + 1, count), last),
        rng.integers(0, len(raw), count),
    )
    label = success(raw[b], raw[a])
    x = np.concatenate((np.abs(latents[a] - latents[b]), latents[b]), 1)
    return torch.as_tensor(x), torch.as_tensor(label, dtype=torch.float32)


class Same:
    def __init__(self, net: nn.Module, rest=None):
        self.net = net.eval()
        self.rest = rest
        """Mean, deviation and share of the two kinds of log durations."""

    @torch.no_grad()
    def __call__(self, anchors, states) -> np.ndarray:
        x = torch.as_tensor(
            np.abs(np.asarray(anchors) - np.asarray(states)), dtype=torch.float32
        )
        y = torch.as_tensor(np.asarray(states), dtype=torch.float32)
        return torch.sigmoid(self.net(torch.cat((x, y), -1))[:, 0]).numpy()

    def cuts(self, latents: np.ndarray) -> list[int]:
        """Steps at which a trajectory stops being the same as its current anchor."""
        out, anchor, size = [], 0, len(latents)
        while anchor < size - 1:
            for begin in range(anchor + 1, size, 64):  # in chunks, for speed only
                rest = latents[begin : begin + 64]
                same = self(np.broadcast_to(latents[anchor], rest.shape), rest)
                moved = np.flatnonzero(same < 0.5)
                if len(moved):
                    break
            else:
                break
            anchor = begin + int(moved[0])
            out.append(anchor)
        return out

    def learn_rest(self, trajectories) -> "Same":
        """How long do states last? Two kinds, passing and resting, found by fitting
        two normal distributions to the log durations (expectation maximization)."""
        logs = []
        for z in trajectories:
            logs.extend(np.log(np.diff(self.cuts(z))))
        x = np.array(logs)
        mean, std, share = (
            np.quantile(x, [0.25, 0.75]),
            np.full(2, x.std()),
            np.full(2, 0.5),
        )
        for _ in range(500):
            like = share * np.exp(-0.5 * ((x[:, None] - mean) / std) ** 2) / std
            part = like / like.sum(1, keepdims=True)
            share, mean = part.mean(0), (part * x[:, None]).sum(0) / part.sum(0)
            std = np.sqrt((part * (x[:, None] - mean) ** 2).sum(0) / part.sum(0)) + 1e-3
        self.rest = mean, std, share
        return self

    def resting(self, duration: int) -> bool:
        mean, std, share = self.rest
        like = share * np.exp(-0.5 * ((np.log(duration) - mean) / std) ** 2) / std
        return bool(like[1] > like[0] or np.log(duration) > mean[1])

    def settled(self, latents: np.ndarray) -> list[int]:
        """Key changes: the first step of each state that rests, the same as it is
        left."""
        cuts = [*self.cuts(latents), len(latents)]
        out = []
        for begin, end in zip(cuts, cuts[1:]):
            if self.resting(end - begin):
                run = latents[begin:end]
                alike = self(np.broadcast_to(run[-1], run.shape), run) >= 0.5
                out.append(
                    begin + int(np.flatnonzero(~alike)[-1]) + 1
                    if not alike.all()
                    else begin
                )
        return out

    def save(self, path: Path) -> None:
        torch.save(self.net.state_dict(), path)

    @classmethod
    def load(cls, path: Path, latent_size: int) -> "Same":
        net = same_net(latent_size)
        net.load_state_dict(torch.load(path))
        return cls(net)


def fit_same(
    abstract,
    adapter: TaskAdapter,
    seed: int,
    *,
    updates: int = 4000,
    pairs: int = 400_000,
    latents: np.ndarray | None = None,
) -> Same:
    """The network on the training demonstrations' pairs, on the CPU. `latents` are the
    abstract encodings of the training rows, if already computed."""
    net = same_net(abstract.config.latent_size)
    torch.manual_seed(int(seed))
    net.apply(
        lambda m: (
            m.reset_parameters() if isinstance(m, (nn.Linear, nn.LayerNorm)) else None
        )
    )
    data = adapter.demonstrations("train")
    if latents is None:
        latents = abstract.encode_observations(data.observations)
    x, label = same_pairs(
        np.asarray(latents, np.float32), data, adapter.success, pairs, int(seed)
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(int(seed))
    for _ in range(updates):
        rows = torch.as_tensor(rng.integers(len(x), size=1024))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[rows])[:, 0], label[rows]
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return Same(net)
