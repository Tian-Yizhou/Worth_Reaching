"""GCIVL progress weights for training the reference route executor.

These weights estimate progress per action in a demonstration. Measuring the
effect of deleting a subgoal requires paired terminal outcomes.

The contribution from row `now` toward row `end` is the fall of the actions needed to
make `end` true, per action, up to the next key change (`models/same.py`) or `end`.
The actions needed come from the offline GCIVL value of the latent-goal executor: with
discount `γ`, a value `v` means about `log(1 + (1 - γ) v) / log γ` actions. Demonstrations
only.
"""

import numpy as np
import torch

from worth_reaching.models.same import Same


def next_changes(same: Same, latents: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """For every row, the first later row that begins a key change, or its episode's
    last row. `same` learns how long states last from 200 demonstrations first."""
    begins = np.concatenate(([0], ends[:-1] + 1))
    trajectories = [latents[b : e + 1] for b, e in zip(begins, ends)]
    chosen = np.random.default_rng(1).choice(
        len(trajectories), min(200, len(trajectories)), replace=False
    )
    same.learn_rest([trajectories[i] for i in chosen])
    out = np.empty(len(latents), np.int64)
    for b, e, z in zip(begins, ends, trajectories):
        stops = np.array([*same.settled(z), len(z) - 1])
        at = np.searchsorted(stops, np.arange(len(z)), side="right")
        out[b : e + 1] = b + stops[np.minimum(at, len(stops) - 1)]
    return out


class ProgressWeight:
    """`contribution(now, end)` for rows of `observations`."""

    def __init__(self, full, executor, observations: np.ndarray, next_change):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gamma = executor.config.discount
        encoded = full.encode_observations(np.asarray(observations, np.float32))
        self.goals = (
            executor.normalize(torch.as_tensor(encoded)).float().to(self.device)
        )
        self.executor = executor.to(self.device)
        self.states = torch.as_tensor(observations, device=self.device)
        self.next_change = next_change

    @torch.no_grad()
    def __call__(self, now: np.ndarray, end: np.ndarray) -> np.ndarray:
        stop = np.minimum(self.next_change[now], end)
        goals = self.goals[torch.as_tensor(end, device=self.device)]
        rows = torch.as_tensor(np.concatenate((now, stop)), device=self.device)
        value = sum(self.executor.value(self.states[rows], goals.repeat(2, 1))) / 2
        left = torch.log((1 + (1 - self.gamma) * value).clamp(1e-4, 1)) / np.log(
            self.gamma
        )
        before, after = np.split(left.cpu().numpy(), 2)
        return (before - after) / np.maximum(stop - now, 1)


# Older experiment scripts import this name.
Contribution = ProgressWeight
