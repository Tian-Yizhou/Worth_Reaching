"""Write collected episodes in the OGBench NPZ layout read by `load_state_archive`.

Each episode contributes its observations `[T + 1, D]` and actions `[T]`; the last
row of an episode is marked terminal and carries a zero action. Discrete actions are
stored one-hot, so continuous and discrete tasks share the archive and window code.
"""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def one_hot(actions: NDArray, size: int) -> NDArray[np.float32]:
    return np.eye(size, dtype=np.float32)[np.asarray(actions, dtype=np.int64)]


def write_state_archive(
    path: Path,
    episodes: list[tuple[NDArray, NDArray]],
    action_size: int,
    **extra: NDArray,
) -> dict[str, int]:
    observations, actions, terminals = [], [], []
    for states, taken in episodes:
        if len(states) != len(taken) + 1 or not len(taken):
            raise ValueError("An episode needs one more observation than actions")
        if taken.ndim == 1:
            taken = one_hot(taken, action_size)
        observations.append(np.asarray(states, np.float32))
        actions.append(np.concatenate((taken, np.zeros((1, action_size)))))
        terminals.append(np.r_[np.zeros(len(taken)), 1].astype(np.uint8))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        observations=np.concatenate(observations),
        actions=np.concatenate(actions).astype(np.float32),
        terminals=np.concatenate(terminals),
        **extra,
    )
    return {
        "episodes": len(episodes),
        "transitions": sum(len(a) for _, a in episodes),
    }
