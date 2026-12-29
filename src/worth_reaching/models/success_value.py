"""The contribution of a next target to final success, learned from executor trials.

The region graph says which states can directly follow which: structure, from play.
Which of them to pursue is decided by their contribution to final success under the
executor that will act, and play cannot tell that, because every demonstrated
transition succeeded. `SuccessValue` Q(z, n, g, b) estimates the probability that the
goal g is reached within the remaining budget b (a fraction of the action limit) when
the executor is sent from state z toward node n next (n = g: the goal alone) and the
same policy decides afterwards. It is fitted on the decisions of the executor's own
trials at training resets, each labelled with its episode's terminal success (Monte
Carlo evaluation of the policy that acted). Rounds of trials with the improved policy
make policy iteration.

Inputs: the latents of state, node and goal, the budget, and the graph's structural
estimates (hops from the state and from the node to the goal, and the edge probability
from the state to the node). An ensemble of bootstrapped members; decisions take the
minimum, which is pessimistic about targets the trials rarely tried.

Hand-set: the ensemble size, network sizes, updates, learning rate and weight decay.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

FEATURES = 3
"""Hops from the state to the goal, hops from the node to the goal, edge state→node."""


def _mlp(inputs: int, width: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(depth):
        layers += [nn.Linear(inputs if i == 0 else width, width), nn.GELU()]
        layers.append(nn.LayerNorm(width))
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


class _Inputs(nn.Module):
    def __init__(self, latent_size: int):
        super().__init__()
        self.latent_size = latent_size
        self.register_buffer("mean", torch.zeros(latent_size))
        self.register_buffer("std", torch.ones(latent_size))

    def inputs(self, *latents: torch.Tensor, extra: tuple = ()) -> torch.Tensor:
        """Normalised latents, then `extra` columns; features last, hops scaled."""
        *extra, f = extra
        scale = torch.tensor([0.1, 0.1, 1.0], device=f.device)
        norm = [(x - self.mean) / self.std for x in latents]
        return torch.cat((*norm, *(e[:, None] for e in extra), f * scale), -1)

    def _numpy(self, fn, *arrays):
        device = self.mean.device
        tensors = [torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in arrays]
        n = len(tensors[0])
        out = []
        for i in range(0, max(n, 1), 8192):
            out.append(fn(*(t[i : i + 8192].to(device) for t in tensors)).cpu().numpy())
        return np.concatenate(out)[:n]


class SuccessValue(_Inputs):
    def __init__(self, latent_size: int, width: int = 256, depth: int = 2, members=4):
        super().__init__(latent_size)
        self.width, self.depth = width, depth
        inputs = 3 * latent_size + 1 + FEATURES
        self.nets = nn.ModuleList(_mlp(inputs, width, depth) for _ in range(members))

    def logits(self, z, n, g, b, f) -> torch.Tensor:
        x = self.inputs(z, n, g, extra=(b, f))
        return torch.stack([net(x)[:, 0] for net in self.nets])

    @torch.no_grad()
    def __call__(self, z, n, g, b, f) -> np.ndarray:
        """P(final success), the minimum over members."""
        return self._numpy(
            lambda *t: torch.sigmoid(self.logits(*t)).min(0).values, z, n, g, b, f
        )


def _normalise(model, latents: np.ndarray) -> None:
    model.mean.copy_(torch.as_tensor(latents.mean(0)))
    model.std.copy_(torch.as_tensor(latents.std(0) + 1e-6))


def _split(groups: np.ndarray, seed: int, share: float = 0.1) -> np.ndarray:
    """Validation mask by whole episodes."""
    unique = np.unique(groups)
    rng = np.random.default_rng([seed, 11])
    held = rng.choice(unique, max(1, int(len(unique) * share)), replace=False)
    return np.isin(groups, held) if len(unique) > 1 else np.zeros(len(groups), bool)


def fit_success(
    samples: dict,
    *,
    updates: int = 1500,
    seed: int,
    device: str = "cpu",
    batch_size: int = 256,
    members: int = 4,
) -> tuple[SuccessValue, dict]:
    """`samples`: arrays z, n, g (latents), b, f, y (terminal success) and episode."""
    torch.manual_seed(seed)
    z, n, g = (np.asarray(samples[k], np.float32) for k in "zng")
    b, f = np.asarray(samples["b"], np.float32), np.asarray(samples["f"], np.float32)
    y = np.asarray(samples["y"], np.float32)
    val = _split(np.asarray(samples["episode"]), seed)
    train = np.flatnonzero(~val)
    model = SuccessValue(z.shape[1], members=members).to(device)
    _normalise(model, np.concatenate((z, n)))
    tensors = [torch.as_tensor(x, device=device) for x in (z, n, g, b, f, y)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = np.random.default_rng([seed, 12])
    boot = [rng.choice(train, len(train)) for _ in range(members)]
    for _ in range(updates):
        losses = []
        for m, rows in enumerate(boot):
            i = torch.as_tensor(rng.choice(rows, batch_size), device=device)
            x = model.inputs(
                *(t[i] for t in tensors[:3]), extra=(tensors[3][i], tensors[4][i])
            )
            logit = model.nets[m](x)[:, 0]
            losses.append(
                nn.functional.binary_cross_entropy_with_logits(logit, tensors[5][i])
            )
        loss = sum(losses)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    report = dict(samples=len(y), positives=float(y.mean()), held_out=int(val.sum()))
    if val.any():
        p = model(z[val], n[val], g[val], b[val], f[val])
        report["held_out_brier"] = float(np.mean((p - y[val]) ** 2))
        report["held_out_base_brier"] = float(np.mean((y[train].mean() - y[val]) ** 2))
        report["held_out_auc"] = _auc(p, y[val])
    return model, report


def _auc(p: np.ndarray, y: np.ndarray) -> float | None:
    pos, neg = p[y > 0.5], p[y <= 0.5]
    if not len(pos) or not len(neg):
        return None
    return float(
        (pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()
    )


def save(path: Path, success: SuccessValue) -> None:
    torch.save(
        dict(
            latent_size=success.latent_size,
            members=len(success.nets),
            success=success.state_dict(),
        ),
        path,
    )


def load(path: Path, device: str = "cpu"):
    saved = torch.load(path, map_location=device, weights_only=False)
    success = SuccessValue(saved["latent_size"], members=saved["members"]).to(device)
    success.load_state_dict(saved["success"])
    return success.eval()
