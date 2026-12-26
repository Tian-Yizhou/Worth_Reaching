"""Evaluate whole instructions by closing a frozen controller around imagined states."""

import numpy as np
import torch

from worth_reaching.models.continuous_completion import FrozenEncoder
from worth_reaching.models.realization import Tracker
from worth_reaching.models.route_executor import KEYS, POINTS, STEPS, RouteExecutor
from worth_reaching.models.unified_jepa import UnifiedJEPA
from worth_reaching.planning.route import Route


@torch.no_grad()
def imagine(
    model: UnifiedJEPA,
    encoder: FrozenEncoder,
    executor: RouteExecutor,
    tracker: Tracker,
    observations: np.ndarray,
    latents: np.ndarray,
    pools: list[list[Route]],
    *,
    steps: int,
    samples: int,
    seed: int,
) -> np.ndarray:
    """Return minus closest normalized goal MSE, averaged over controller draws.

    Each start has a common terminal goal. Only the frozen executor sees the route.
    Parallel axes are start, simulation draw and candidate, in that order.
    """
    count = len(pools[0]) if pools else 0
    routes = [r.targets for pool in pools for r in pool]
    if (
        min(steps, samples, count) < 1
        or len(pools) != len(observations)
        or len(latents) != len(pools)
        or any(len(pool) != count for pool in pools)
        or any(len(r) > POINTS for r in routes)
        or any(not np.array_equal(r.goal, pool[0].goal) for pool in pools for r in pool)
    ):
        raise ValueError("inconsistent candidate pools or rollout size")
    device = model.mean.device
    executor.model.to(device)
    tracker.to(device)
    gen = torch.Generator(device=device).manual_seed(seed)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    def expand(x):
        return x.repeat_interleave(samples * count, dim=0)

    n = len(routes) * samples
    obs_mean, obs_scale = tensor(encoder.mean), tensor(encoder.scale)
    initial = (tensor(observations) - obs_mean) / obs_scale
    state = expand(torch.cat((model.normalize(tensor(latents)), initial), -1))
    goal = expand(model.normalize(tensor(np.stack([p[0].goal for p in pools]))))
    # Use the same route packing, keyframe flow, cadence and tracker as RouteFollower.
    flat, slots = executor.pack_routes(routes)
    route = tensor(np.concatenate((flat, slots), axis=-1)).view(len(pools), count, -1)
    route = route.repeat_interleave(samples, dim=0).reshape(n, -1)
    mean, scale, step_scale = map(
        tensor, (executor.mean, executor.scale, executor.step_scale)
    )
    offsets = tensor(STEPS / executor.longest).expand(n, -1)
    best = state.new_full((n,), torch.inf)
    for t in range(steps):
        obs = state[:, len(model.mean) :] * obs_scale + obs_mean
        if t % 16 == 0:
            condition = torch.cat(((obs - mean) / scale, offsets, route), -1)
            noise = torch.randn(
                (len(pools) * samples, KEYS * obs.shape[1]),
                device=device,
                generator=gen,
            )
            move = executor.integrate(condition, noise.repeat_interleave(count, dim=0))
            keys = obs[:, None] + move.view(n, KEYS, -1) * step_scale
        index = int(np.searchsorted(STEPS, t % 16, side="right"))
        gap = min(int(STEPS[index]) - t % 16, tracker.config.reach)
        action = tracker(obs, keys[:, index], obs.new_full((n, 1), gap)).clamp(-1, 1)
        state = model.advance(state, action)
        error = (state[:, : len(model.mean)] - goal).square().mean(-1)
        best = torch.minimum(best, error)
    if not torch.isfinite(state).all() or not torch.isfinite(best).all():
        raise ValueError("non-finite imagined trajectory")
    return -best.view(len(pools), samples, count).mean(1).cpu().numpy()
