"""Regions, the graph of their direct successions, and hops to a goal, from play.

A **region** is a set of real states that the task's own success test cannot tell
apart, for example "the lock is open" with the arm anywhere. `RegionTest` learns this
equivalence on pairs of frozen abstract latents. Nobody names the regions or labels
which ones matter.

Each demonstration becomes a sequence of regions: the settled key changes of `Same`,
merged where the region test cannot tell consecutive ones apart. Play that changes
nothing the test reads, such as dancing with the arm before unlocking, leaves no node.
Consecutive nodes are the graph's edges: one region directly followed another in some
demonstration.

`EdgeTest` learns from these edges which region can directly follow which: positives
are consecutive nodes of any demonstration, negatives are random pairs of nodes.
`HopValue` learns how many region changes separate a region from a goal,
V(z, g) = -(1 - gamma^h) / (1 - gamma), by value iteration over the learned graph: the
backup takes the best of the demonstration's own next node, the goal itself and a random
sample of nodes from all demonstrations, each counted only if the edge test says it
directly follows. Backing up only the demonstrated next node would learn the hops of
play, not the fewest hops (play in Cube Double moves cubes at random, so the useful
successor is rarely the demonstrated one). A detour taken in one demonstration is thus
skipped when a node from another demonstration bypasses it, and a change that every
demonstration needed (unlocking before opening) is kept, because no edge bypasses it.
Edges and hops are learned from data, never labelled by hand, and no pair of regions is
enumerated: each backup looks at a fixed-size random sample.

Hand-set: the network sizes, gamma, the expectile, the goal mixture, the candidate
sample size, the 0.5 edge threshold, the near-pair spacing and share of the region
test, and the update counts.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

NEAR, NEAR_SHARE = 250, 0.9
"""Region-test pairs: within this many rows of one demonstration, this share."""
MATES, MATE_SAMPLES = 8, 50_000
"""Region-mates kept per row, found among this many random rows of the archive."""


def _mlp(inputs: int, width: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(depth):
        layers += [nn.Linear(inputs if i == 0 else width, width), nn.GELU()]
        layers.append(nn.LayerNorm(width))
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


def _batched(fn, *arrays: np.ndarray, size: int = 65536) -> np.ndarray:
    n = len(arrays[0])
    return np.concatenate(
        [fn(*(a[i : i + size] for a in arrays)) for i in range(0, max(n, 1), size)]
    )[:n]


class RegionTest(nn.Module):
    """P(two latents lie in one region): both pass the success test with the other as
    the goal. Symmetric by construction of its features."""

    def __init__(self, latent_size: int, width: int = 512):
        super().__init__()
        self.latent_size, self.width = latent_size, width
        self.net = _mlp(3 * latent_size, width, 2)
        self.register_buffer("mean", torch.zeros(latent_size))
        self.register_buffer("std", torch.ones(latent_size))

    def logits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a, b = (a - self.mean) / self.std, (b - self.mean) / self.std
        return self.net(torch.cat(((a - b).abs(), a + b, a * b), -1))[:, 0]

    @torch.no_grad()
    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
        device = self.mean.device

        def run(x, y):
            x = torch.as_tensor(x, dtype=torch.float32, device=device)
            y = torch.as_tensor(y, dtype=torch.float32, device=device)
            return torch.sigmoid(self.logits(x, y)).cpu().numpy()

        return _batched(run, a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]))


def region_pairs(
    ends: np.ndarray, success, observations: np.ndarray, count: int, rng
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows `a`, `b` and labels: mostly near pairs in one demonstration, some anywhere."""
    a = rng.integers(0, len(observations), count)
    last = ends[np.searchsorted(ends, a)]
    b = np.where(
        rng.random(count) < NEAR_SHARE,
        np.minimum(a + rng.integers(1, NEAR + 1, count), last),
        rng.integers(0, len(observations), count),
    )
    label = success(observations[b], observations[a]) & success(
        observations[a], observations[b]
    )
    return a, b, label


_MINING: dict = {}


def _mine(anchor: np.ndarray, seed: int, samples: int, keep: int) -> np.ndarray:
    observations, episode, success = (
        _MINING["observations"],
        _MINING["episode"],
        _MINING["success"],
    )
    rng = np.random.default_rng([seed, 5, int(anchor[0]) if len(anchor) else 0])
    out = np.full((len(anchor), keep), -1, dtype=np.int64)
    chunk = max(1, 2_000_000 // samples)
    for lo in range(0, len(anchor), chunk):
        rows = anchor[lo : lo + chunk]
        found = rng.integers(0, len(observations), (len(rows), samples))
        a, b = observations[rows][:, None], observations[found]
        ok = success(b, a) & success(a, b) & (episode[found] != episode[rows][:, None])
        for i, hit in enumerate(ok):
            picked = found[i][hit][:keep]
            out[lo + i, : len(picked)] = picked
    return out


def region_mates(
    observations: np.ndarray,
    ends: np.ndarray,
    success,
    rows: np.ndarray,
    *,
    seed: int,
    samples: int = MATE_SAMPLES,
    keep: int = MATES,
    workers: int = 16,
) -> np.ndarray:
    """For each of `rows`, up to `keep` rows of *other* demonstrations in its region
    (the success test both ways), among `samples` random rows; -1 pads.

    Models fitted only on pairs from one demonstration learn "from my demonstration"
    instead of "in my region": there, whatever the success test ignores (the arm, a
    cube's yaw) is also nearly unchanged. Region-mates from other demonstrations break
    that shortcut. They use the same label, the success test on demonstration states.
    """
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    _MINING.update(
        observations=observations,
        episode=np.searchsorted(ends, np.arange(len(observations))),
        success=success,
    )
    parts = np.array_split(np.asarray(rows), max(1, min(workers, len(rows))))
    if workers <= 1 or len(parts) == 1:
        return np.concatenate([_mine(p, seed, samples, keep) for p in parts])
    # Fork shares the archive with the workers; they use only numpy.
    with ProcessPoolExecutor(len(parts), mp_context=get_context("fork")) as pool:
        done = [pool.submit(_mine, p, seed, samples, keep) for p in parts]
        return np.concatenate([f.result() for f in done])


def _swap(rows: np.ndarray, mates: np.ndarray, rng, share: float) -> np.ndarray:
    """Replace each row by one of its region-mates, with this share, where one exists."""
    pick = mates[np.arange(len(rows)), rng.integers(0, mates.shape[1], len(rows))]
    return np.where((rng.random(len(rows)) < share) & (pick >= 0), pick, rows)


def fit_region_test(
    latents: np.ndarray,
    ends: np.ndarray,
    observations: np.ndarray,
    success,
    *,
    updates: int,
    seed: int,
    batch_size: int = 2048,
    device: str = "cpu",
    anchors: tuple[np.ndarray, np.ndarray] | None = None,
) -> RegionTest:
    """`anchors` (rows and their region-mates) add a third of positives across
    demonstrations to the near and random pairs."""
    torch.manual_seed(seed)
    model = RegionTest(latents.shape[1]).to(device)
    model.mean.copy_(torch.as_tensor(latents.mean(0)))
    model.std.copy_(torch.as_tensor(latents.std(0) + 1e-6))
    z = torch.as_tensor(latents, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = np.random.default_rng([seed, 1])
    usable = None
    if anchors is not None:
        usable = np.flatnonzero(anchors[1][:, 0] >= 0)
    for _ in range(updates):
        a, b, y = region_pairs(ends, success, observations, batch_size, rng)
        if usable is not None and len(usable):
            third = batch_size // 3
            i = rng.choice(usable, third)
            a[:third] = anchors[0][i]
            b[:third] = _swap(anchors[0][i], anchors[1][i], rng, 1.0)
            y[:third] = True
        loss = nn.functional.binary_cross_entropy_with_logits(
            model.logits(z[a], z[b]),
            torch.as_tensor(y, dtype=torch.float32, device=device),
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def region_sequences(
    latents: np.ndarray, ends: np.ndarray, settled, test: RegionTest
) -> list[np.ndarray]:
    """Rows of each demonstration's regions, in order: its first row, then each settled
    key change that the region test tells apart from the last kept node."""
    begins = np.r_[0, ends[:-1] + 1]
    out = []
    for a, b in zip(begins, ends):
        z = latents[a : b + 1]
        candidates = np.unique([0, *settled(z)])
        kept = [0]
        for c in candidates[1:]:
            if test(z[kept[-1]][None], z[c][None])[0] < 0.5:
                kept.append(int(c))
        out.append(a + np.asarray(kept, dtype=np.int64))
    return out


class EdgeTest(nn.Module):
    """P(region `b` can directly follow region `a`: at most one change)."""

    def __init__(self, latent_size: int, width: int = 256):
        super().__init__()
        self.latent_size, self.width = latent_size, width
        self.net = _mlp(3 * latent_size, width, 2)
        self.register_buffer("mean", torch.zeros(latent_size))
        self.register_buffer("std", torch.ones(latent_size))

    def logits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a, b = (a - self.mean) / self.std, (b - self.mean) / self.std
        return self.net(torch.cat((a, b, b - a), -1))[..., 0]

    @torch.no_grad()
    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
        device = self.mean.device

        def run(x, y):
            x = torch.as_tensor(x, dtype=torch.float32, device=device)
            y = torch.as_tensor(y, dtype=torch.float32, device=device)
            return torch.sigmoid(self.logits(x, y)).cpu().numpy()

        return _batched(run, a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]))


def fit_edge_test(
    latents: np.ndarray,
    graph: "Graph",
    *,
    updates: int,
    seed: int,
    batch_size: int = 2048,
    device: str = "cpu",
    mates: np.ndarray | None = None,
) -> EdgeTest:
    """Consecutive nodes of any demonstration against random pairs of nodes, half each.
    With `mates` (per node), one end of a positive is often a region-mate from another
    demonstration, so an unchanged part need only lie in the same region, not be
    identical."""
    torch.manual_seed(seed)
    model = EdgeTest(latents.shape[1]).to(device)
    model.mean.copy_(torch.as_tensor(latents.mean(0)))
    model.std.copy_(torch.as_tensor(latents.std(0) + 1e-6))
    z = torch.as_tensor(latents, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = np.random.default_rng([seed, 4])
    nodes = np.flatnonzero(graph.has_next)
    half = batch_size // 2
    label = torch.cat((torch.ones(half), torch.zeros(half))).to(device)
    for _ in range(updates):
        i = rng.choice(nodes, batch_size)
        other = np.r_[i[:half] + 1, rng.integers(0, len(graph.rows), half)]
        a, b = graph.rows[i], graph.rows[other]
        if mates is not None:
            end = rng.random(half) < 0.5
            a[:half] = np.where(
                end, a[:half], _swap(a[:half], mates[i[:half]], rng, 0.7)
            )
            b[:half] = np.where(
                end, _swap(b[:half], mates[other[:half]], rng, 0.7), b[:half]
            )
        loss = nn.functional.binary_cross_entropy_with_logits(
            model.logits(z[a], z[b]), label
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@dataclass(frozen=True, slots=True)
class HopConfig:
    gamma: float = 0.9
    """Discount per region change."""
    expectile: float = 0.9
    width: int = 512
    depth: int = 3
    updates: int = 30_000
    batch_size: int = 512
    candidates: int = 128
    """Random nodes from all demonstrations offered to each backup."""
    learning_rate: float = 3e-4
    target_rate: float = 0.005
    current_share: float = 0.2
    """Goals equal to the node itself."""
    future_share: float = 0.5
    """Goals later in the node's own demonstration (geometric in hops)."""
    mate_share: float = 0.5
    """Goals replaced by a region-mate from another demonstration, where one exists."""


class HopValue(nn.Module):
    """V(z, g) <= 0 over regions, an ensemble of two; hops = log(1 + (1-gamma) V) / log
    gamma."""

    def __init__(self, latent_size: int, config: HopConfig):
        super().__init__()
        self.latent_size, self.config = latent_size, config
        self.nets = nn.ModuleList(
            _mlp(2 * latent_size, config.width, config.depth) for _ in range(2)
        )
        self.register_buffer("mean", torch.zeros(latent_size))
        self.register_buffer("std", torch.ones(latent_size))

    def values(self, z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        x = torch.cat(((z - self.mean) / self.std, (g - self.mean) / self.std), -1)
        return torch.stack([net(x)[:, 0] for net in self.nets])

    @torch.no_grad()
    def hops(self, z: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Estimated region changes from each `z` to each `g` (broadcast)."""
        z, g = np.broadcast_arrays(np.asarray(z), np.asarray(g))
        device = self.mean.device
        gamma = self.config.gamma

        def run(x, y):
            x = torch.as_tensor(x, dtype=torch.float32, device=device)
            y = torch.as_tensor(y, dtype=torch.float32, device=device)
            v = self.values(x, y).min(0).values.clamp(max=0.0)
            inside = (1 + (1 - gamma) * v).clamp(min=1e-6)
            return (torch.log(inside) / np.log(gamma)).cpu().numpy()

        return _batched(run, z.reshape(-1, z.shape[-1]), g.reshape(-1, g.shape[-1]))


class Graph:
    """Nodes of all demonstrations' region sequences, flattened, with their successors."""

    def __init__(self, sequences: list[np.ndarray]):
        self.rows = np.concatenate(sequences)
        lengths = np.array([len(s) for s in sequences])
        starts = np.r_[0, np.cumsum(lengths)[:-1]]
        self.position = np.concatenate([np.arange(n) for n in lengths])
        self.last = np.repeat(starts + lengths - 1, lengths)
        self.has_next = np.arange(len(self.rows)) < self.last

    def goals(self, nodes: np.ndarray, config: HopConfig, rng) -> np.ndarray:
        """Goal nodes: the node itself, a later node of its own sequence, or any node."""
        u = rng.random(len(nodes))
        ahead = rng.geometric(1 - config.gamma, len(nodes))
        later = np.minimum(nodes + ahead, self.last[nodes])
        anywhere = rng.integers(0, len(self.rows), len(nodes))
        return np.where(
            u < config.current_share,
            nodes,
            np.where(u < config.current_share + config.future_share, later, anywhere),
        )


def _expectile(diff: torch.Tensor, tau: float) -> torch.Tensor:
    weight = torch.where(diff > 0, tau, 1 - tau)
    return (weight * diff**2).mean()


def fit_hop_value(
    latents: np.ndarray,
    observations: np.ndarray,
    graph: Graph,
    success,
    config: HopConfig,
    edge: EdgeTest,
    *,
    seed: int,
    device: str = "cpu",
    validation: tuple[np.ndarray, np.ndarray, Graph] | None = None,
    mates: np.ndarray | None = None,
) -> tuple[HopValue, dict]:
    """Value iteration over the learned graph. Reward -1 per change; a node already in
    the goal's region (the success test on the demonstration's observations) ends. The
    successor is the best of the demonstrated next node, the goal and `candidates`
    random nodes, each only if `edge` says it directly follows."""
    torch.manual_seed(seed)
    model = HopValue(latents.shape[1], config).to(device)
    model.mean.copy_(torch.as_tensor(latents.mean(0)))
    model.std.copy_(torch.as_tensor(latents.std(0) + 1e-6))
    target = HopValue(latents.shape[1], config).to(device)
    target.load_state_dict(model.state_dict())
    target.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    rng = np.random.default_rng([seed, 2])
    z_all = torch.as_tensor(latents, dtype=torch.float32, device=device)

    edge = edge.to(device)
    k = config.candidates

    def batch(g: Graph, obs: np.ndarray, z: torch.Tensor, r, m=None):
        nodes = r.choice(np.flatnonzero(g.has_next), config.batch_size)
        goals = g.goals(nodes, config, r)
        s, n, t = g.rows[nodes], g.rows[nodes + 1], g.rows[goals]
        if m is not None:
            t = _swap(t, m[goals], r, config.mate_share)
        c = g.rows[r.integers(0, len(g.rows), (len(nodes), k))]
        done = success(obs[s], obs[t])
        return z[s], z[n], z[t], z[c], torch.as_tensor(done, device=device)

    def loss_of(m, tgt, zs, zn, zg, zc, done):
        with torch.no_grad():
            best = tgt.values(zn, zg).min(0).values
            near = torch.sigmoid(edge.logits(zs, zg)) >= 0.5
            best = torch.where(near, torch.zeros_like(best), best)
            if k:
                b = len(zs)
                zsk = zs[:, None].expand(-1, k, -1).reshape(b * k, -1)
                zgk = zg[:, None].expand(-1, k, -1).reshape(b * k, -1)
                flat = zc.reshape(b * k, -1)
                ok = (torch.sigmoid(edge.logits(zsk, flat)) >= 0.5).view(b, k)
                vc = tgt.values(flat, zgk).min(0).values.view(b, k)
                vc = torch.where(ok, vc, torch.full_like(vc, -float("inf")))
                best = torch.maximum(best, vc.max(1).values)
            best = best.clamp(max=0.0)
            q = -(~done).float() + config.gamma * (~done).float() * best
        v = m.values(zs, zg)
        return sum(_expectile(q - vi, config.expectile) for vi in v)

    history = []
    if not graph.has_next.any():
        raise ValueError("no region edges in the demonstrations")
    for step in range(config.updates):
        loss = loss_of(model, target, *batch(graph, observations, z_all, rng, mates))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for p, q in zip(model.parameters(), target.parameters()):
                q.data.mul_(1 - config.target_rate).add_(config.target_rate * p.data)
        if validation is not None and (step + 1) % max(1, config.updates // 10) == 0:
            zv_np, ov, gv = validation
            zv = torch.as_tensor(zv_np, dtype=torch.float32, device=device)
            vr = np.random.default_rng([seed, 3])
            with torch.no_grad():
                val = loss_of(model, target, *batch(gv, ov, zv, vr)).item()
            history.append(dict(update=step + 1, train=loss.item(), val=val))
    return model.eval(), dict(history=history)


def save(
    path: Path, test: RegionTest, edge: EdgeTest, value: HopValue, pool: np.ndarray
) -> None:
    torch.save(
        dict(
            latent_size=test.latent_size,
            test=test.state_dict(),
            edge=edge.state_dict(),
            value=value.state_dict(),
            hop=asdict(value.config),
            pool=pool,
        ),
        path,
    )


def load(path: Path, device: str = "cpu"):
    """The region test, edge test, hop value and the node pool of a fitted graph."""
    saved = torch.load(path, map_location=device, weights_only=False)
    test = RegionTest(saved["latent_size"]).to(device)
    test.load_state_dict(saved["test"])
    edge = EdgeTest(saved["latent_size"]).to(device)
    edge.load_state_dict(saved["edge"])
    value = HopValue(saved["latent_size"], HopConfig(**saved["hop"])).to(device)
    value.load_state_dict(saved["value"])
    pool = np.asarray(saved["pool"], np.float32)
    return test.eval(), edge.eval(), value.eval(), pool
