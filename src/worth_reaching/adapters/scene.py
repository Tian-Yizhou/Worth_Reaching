"""OGBench Scene (`scene-play-v0`) behind the task interface.

Wraps the existing Scene code unchanged: the state archive loader, the official success
predicate on cube, drawer, window and button states, the seeded official resets and
their split seeds.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from worth_reaching.data.ogbench import StateArchive, load_state_archive
from worth_reaching.tasks.ogbench_manipulation.spec import (
    ACTION_SIZE,
    SCENE,
    SEED_OFFSETS,
    TASKS,
)


class SceneEpisodes:
    def __init__(self) -> None:
        from worth_reaching.tasks.ogbench_manipulation.scene import Scene

        self.env = Scene()

    def reset(self, task: int, seed: int) -> tuple[NDArray, NDArray]:
        start = self.env.capture(task, seed)
        return start.observation, start.goal

    def step(self, action: NDArray) -> tuple[NDArray, bool, bool]:
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


@dataclass(frozen=True)
class SceneAdapter:
    data_dir: Path = Path("results/datasets/ogbench")
    name: str = SCENE.dataset
    observation_size: int = SCENE.observation_size
    action_size: int = ACTION_SIZE
    action_limit: int = SCENE.action_limit
    tasks: tuple[int, ...] = TASKS
    _loaded: dict = field(default_factory=dict, repr=False, compare=False)

    def success(self, observations: NDArray, goals: NDArray) -> NDArray[np.bool_]:
        from worth_reaching.evaluation.scene_reachability import scene_success

        return scene_success(np.asarray(observations), np.asarray(goals))

    def demonstrations(self, split: str) -> StateArchive:
        if split not in ("train", "val"):
            raise ValueError("Scene demonstrations come in 'train' and 'val'")
        if split not in self._loaded:
            suffix = "-val" if split == "val" else ""
            self._loaded[split] = load_state_archive(
                Path(self.data_dir) / f"{SCENE.dataset}{suffix}.npz",
                observation_size=self.observation_size,
                action_size=self.action_size,
            )
        return self._loaded[split]

    def starts(self, split: str, repeats: int) -> list[tuple[int, int]]:
        first = SCENE.seed_base + SEED_OFFSETS[split]
        return [
            (task, seed)
            for task in self.tasks
            for seed in range(first, first + repeats)
        ]

    def episodes(self) -> SceneEpisodes:
        return SceneEpisodes()
