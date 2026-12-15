"""A value trained by dynamic programming over subgoals (docs/value-dp.md).

`V*(s, x, b)` is the probability of reaching the target `x` (an abstract latent) within
`b` actions along the best chain of subgoals. It is composed from short hops and never
regressed for the whole way at once, so along a successful episode it rises as each
subgoal is completed, where the one-shot goal value stays flat.

Hops are the offline goal head at time cost 0 (`OptionValue.hop_score`), used only
between consecutive points of a chain the completion model proposes from the archive
state's history toward the target: from the state to the first point, between points,
and from the last point to the target. The chain's resolution is the completion's own
(its query offsets scale with the budget).

Targets come from fitted value iteration over archive tuples `(history, s, x, b)`:

- the candidates of a tuple are its proposed chains, each worth the product of its
  hops, and each chain's first point followed by the previous round's value,
  `hop(s, p, k) · V*_{i-1}(p, x, b − k)` (no such candidates in round 0);
- the target is the best candidate, chosen by the other heads (held out), so a head's
  target carries none of its own selection noise;
- each round fits a network on the previous round's targets: the previous round is the
  target network.

Targets `x` are later states of the same episode (hindsight) or states of other
episodes, where detours are needed most often. Every target is the value of a plan the
hops can carry out, so none is the one-shot estimate of the whole way.
"""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import Tensor, nn

from worth_reaching.data.trajectory_windows import (
    CompletionContext,
    ContinuousTrajectories,
    query_offsets,
)
from worth_reaching.models.gcivl import layer_norm_mlp
from worth_reaching.models.training import restore_weights, tensor


@dataclass(frozen=True, slots=True)
class ChainValueConfig:
    tuples: int = 200_000
    """Archive tuples `(history, s, x, b)` the targets are computed on."""
    chains: int = 16
    """Chains the completion proposes per tuple."""
    other_goals: float = 0.5
    """Share of targets drawn from other episodes."""
    min_budget: int = 50
    max_budget: int = 750
    rounds: int = 3
    """Value-iteration rounds after the distillation round."""
    updates: int = 30_000
    """Updates per round."""
    batch_size: int = 1024
    learning_rate: float = 3e-4
    width: int = 512
    depth: int = 3
    bootstrap: float = 0.8
    """Share of every batch each head trains on."""

    def __post_init__(self) -> None:
        if min(self.tuples, self.chains, self.updates, self.batch_size) < 1:
            raise ValueError("Use positive counts")
        if not 1 <= self.min_budget <= self.max_budget:
            raise ValueError("Use 1 <= min_budget <= max_budget")
        if not 0 <= self.other_goals <= 1 or not 0 < self.bootstrap <= 1:
            raise ValueError("Use shares in [0, 1]")
        if self.rounds < 0 or self.width < 1 or self.depth < 1:
            raise ValueError("Use non-negative rounds and positive sizes")


class ChainValueNet(nn.Module):
    """One logit per head for `[s, x, x − s, b / limit]`."""

    def __init__(
        self, latent_size: int, heads: int, limit: int, config: ChainValueConfig
    ):
        super().__init__()
        self.limit = limit
        self.heads = nn.ModuleList(
            layer_norm_mlp(3 * latent_size + 1, config.width, 1, config.depth)
            for _ in range(heads)
        )

    def forward(self, states: Tensor, targets: Tensor, budgets: Tensor) -> Tensor:
        features = torch.cat(
            [states, targets, targets - states, budgets[:, None] / self.limit], dim=-1
        )
        return torch.stack([head(features)[:, 0] for head in self.heads])


class ChainValue:
    def __init__(self, net: ChainValueNet, config: ChainValueConfig):
        self.net, self.config = net.eval(), config

    @property
    def heads(self) -> int:
        return len(self.net.heads)

    @torch.no_grad()
    def score(
        self, states: np.ndarray, targets: np.ndarray, budgets: np.ndarray, chunk=65536
    ) -> np.ndarray:
        """`V*` of each (state, target, budget) row for every head, shape (heads, rows)."""
        device = next(self.net.parameters()).device
        out = []
        budgets = np.broadcast_to(np.asarray(budgets, np.float32), (len(states),))
        for begin in range(0, len(states), chunk):
            part = slice(begin, begin + chunk)
            out.append(
                torch.sigmoid(
                    self.net(
                        tensor(states[part]).to(device),
                        tensor(targets[part]).to(device),
                        tensor(np.ascontiguousarray(budgets[part])).to(device),
                    )
                ).cpu()
            )
        return torch.cat(out, dim=1).numpy()

    @property
    def weights(self) -> dict:
        net = self.net
        return {
            "config": asdict(self.config),
            "latent_size": np.array(net.heads[0][0].in_features // 3),
            "heads": np.array(len(net.heads)),
            "limit": np.array(net.limit),
            "state": {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
        }

    @classmethod
    def from_weights(cls, values: dict) -> "ChainValue":
        settings = {
            k: v.item() if isinstance(v, np.ndarray) else v
            for k, v in values["config"].items()
        }
        config = ChainValueConfig(**settings)
        net = ChainValueNet(
            int(values["latent_size"]),
            int(values["heads"]),
            int(values["limit"]),
            config,
        )
        return cls(restore_weights(net, values["state"]), config)


@dataclass(frozen=True)
class ChainTargets:
    """Per tuple: the state and target latents, the budget, every chain's first point
    and its offset, the hop to it and the chain's product, per value head."""

    states: np.ndarray  # (N, L)
    targets: np.ndarray  # (N, L)
    budgets: np.ndarray  # (N,)
    other: np.ndarray  # (N,) whether the target is from another episode
    first_points: np.ndarray  # (N, C, L)
    first_offsets: np.ndarray  # (N,)
    first_hops: np.ndarray  # (H, N, C)
    products: np.ndarray  # (H, N, C)

    @staticmethod
    def concatenate(parts: list["ChainTargets"]) -> "ChainTargets":
        axis = {"first_hops": 1, "products": 1}
        return ChainTargets(
            **{
                name: np.concatenate(
                    [getattr(p, name) for p in parts], axis.get(name, 0)
                )
                for name in ChainTargets.__dataclass_fields__
            }
        )


def sample_tuples(
    archive: ContinuousTrajectories,
    count: int,
    config: ChainValueConfig,
    history: int,
    rng: np.random.Generator,
):
    """Rows of the archive: (state row, target row, budget, other, history context)."""
    lengths = archive.episode_lengths
    begins = archive.ends - lengths
    eligible = np.flatnonzero(lengths > config.min_budget)
    episodes = rng.choice(eligible, size=count)
    first, end = begins[episodes], archive.ends[episodes]
    start = rng.integers(first, end - config.min_budget)
    budgets = rng.integers(config.min_budget, config.max_budget + 1, count)
    reach = np.minimum(budgets, end - start)
    hindsight = start + rng.integers(1, reach + 1)
    other = rng.random(count) < config.other_goals
    elsewhere = rng.choice(eligible, size=count)
    elsewhere = np.where(
        elsewhere == episodes, (elsewhere + 1) % len(lengths), elsewhere
    )
    random_rows = begins[elsewhere] + rng.integers(0, lengths[elsewhere] + 1)
    targets = np.where(other, random_rows, hindsight)
    indexes = start[:, None] + np.arange(1 - history, 1)
    present = indexes >= first[:, None]
    rows = np.maximum(indexes, first[:, None])
    incoming = indexes > first[:, None]
    action_rows = np.where(incoming, indexes - 1, first[:, None])
    return (
        start,
        targets,
        budgets.astype(np.int32),
        other,
        rows,
        present,
        incoming,
        action_rows,
    )


@torch.no_grad()
def chain_targets(
    completion,
    value,
    archive: ContinuousTrajectories,
    count: int,
    config: ChainValueConfig,
    seed: int,
) -> ChainTargets:
    """Propose chains for `count` archive tuples and value their hops."""
    rng = np.random.default_rng(seed)
    history = completion.config.history
    start, goal_rows, budgets, other, rows, present, incoming, action_rows = (
        sample_tuples(archive, count, config, history, rng)
    )
    spans = np.minimum(budgets, completion.config.max_horizon).astype(np.int32)
    offsets = query_offsets(spans, completion.config.queries)
    context = CompletionContext(
        archive.observations[rows].astype(np.float32),
        np.where(incoming[..., None], archive.actions[action_rows], 0).astype(
            np.float32
        ),
        present,
        archive.observations[goal_rows].astype(np.float32),
        budgets,
        offsets,
    )
    routes, _ = completion.propose(context, seed, candidates=config.chains)
    count, chains, points, size = routes.shape
    states = completion.encode_observations(archive.observations[start])
    targets = completion.encode_observations(archive.observations[goal_rows])
    offsets = np.maximum(offsets, 1)
    gaps = np.diff(
        np.concatenate([offsets, np.maximum(budgets, offsets[:, -1] + 1)[:, None]], 1),
        axis=1,
    )  # (N, P): point j -> next point (the last: -> target)
    ends = np.concatenate(
        [
            routes[:, :, 1:],
            np.broadcast_to(targets[:, None, None], (count, chains, 1, size)),
        ],
        axis=2,
    )
    between = value.hop_score(
        routes.reshape(-1, size),
        ends.reshape(-1, size),
        np.repeat(gaps[:, None], chains, 1).reshape(-1),
    ).reshape(-1, count, chains, points)
    first_hops = value.hop_score(
        np.repeat(states, chains, 0),
        routes[:, :, 0].reshape(-1, size),
        np.repeat(offsets[:, 0], chains),
    ).reshape(-1, count, chains)
    return ChainTargets(
        states=states,
        targets=targets,
        budgets=budgets,
        other=other,
        first_points=routes[:, :, 0].astype(np.float32),
        first_offsets=offsets[:, 0].astype(np.int32),
        first_hops=first_hops.astype(np.float32),
        products=(first_hops * between.prod(-1)).astype(np.float32),
    )


def held_out_best(candidates: np.ndarray) -> np.ndarray:
    """For each head, the candidate the other heads rank first, valued by that head:
    (heads, N, K) -> (heads, N)."""
    heads = len(candidates)
    total = candidates.sum(0)
    out = np.empty(candidates.shape[:2], np.float32)
    for head in range(heads):
        others = (total - candidates[head]) / max(heads - 1, 1)
        best = np.argmax(others, axis=-1)
        out[head] = np.take_along_axis(candidates[head], best[:, None], -1)[:, 0]
    return out


def round_targets(data: ChainTargets, previous: ChainValue | None) -> np.ndarray:
    """Targets for one round, shape (heads, N)."""
    candidates = data.products
    if previous is not None:
        count, chains, size = data.first_points.shape
        tails = previous.score(
            data.first_points.reshape(-1, size),
            np.repeat(data.targets, chains, 0),
            np.repeat(np.maximum(data.budgets - data.first_offsets, 1), chains),
        ).reshape(-1, count, chains)
        heads = len(candidates)
        tails = tails[np.arange(heads) % len(tails)]
        candidates = np.concatenate([candidates, data.first_hops * tails], axis=-1)
    return held_out_best(candidates)


def fit_round(
    data: ChainTargets,
    labels: np.ndarray,
    config: ChainValueConfig,
    limit: int,
    seed: int,
    device: torch.device,
    init: ChainValue | None = None,
    log=print,
) -> ChainValue:
    heads, size = len(labels), data.states.shape[1]
    torch.manual_seed(seed)
    net = ChainValueNet(size, heads, limit, config)
    if init is not None:
        net.load_state_dict(init.net.state_dict())
    net.to(device).train()
    states, targets = tensor(data.states).to(device), tensor(data.targets).to(device)
    budgets = tensor(data.budgets.astype(np.float32)).to(device)
    y = tensor(np.clip(labels, 0, 1)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate)
    generator = torch.Generator(device=device).manual_seed(seed)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    for update in range(config.updates):
        batch = torch.randint(
            0, len(states), (config.batch_size,), device=device, generator=generator
        )
        logits = net(states[batch], targets[batch], budgets[batch])
        mask = (
            torch.rand(logits.shape, device=device, generator=generator)
            < config.bootstrap
        ).float()
        loss = (loss_fn(logits, y[:, batch]) * mask).sum() / mask.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update % 5000 == 0 or update == config.updates - 1:
            log(f"    update {update:>6} loss {loss.item():.4f}")
    return ChainValue(net.eval(), config)
