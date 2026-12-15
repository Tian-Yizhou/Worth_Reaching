"""State-based OGBench manipulation tasks behind the task interface.

The tasks share the robot, the archive format, the seeded official resets and their
split seeds; each adapter adds its task's success test. The adapters wrap the existing
environment code unchanged.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from numpy.typing import NDArray

from worth_reaching.data.ogbench import StateArchive, load_state_archive
from worth_reaching.tasks.ogbench_manipulation.spec import (
    ACTION_SIZE,
    SEED_OFFSETS,
    TASKS,
    ManipulationTask,
)


class ManipulationEpisodes:
    def __init__(self, benchmark: ManipulationTask) -> None:
        from worth_reaching.tasks.ogbench_manipulation.environment import Manipulation

        self.env = Manipulation(benchmark)

    def reset(self, task: int, seed: int) -> tuple[NDArray, NDArray]:
        start = self.env.capture(task, seed)
        return start.observation, start.goal

    def step(self, action: NDArray) -> tuple[NDArray, bool, bool]:
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


@lru_cache(maxsize=4)
def _archive(path: Path, observation_size: int) -> StateArchive:
    # Kept outside the adapter so that adapters sent to worker processes stay small.
    return load_state_archive(
        path, observation_size=observation_size, action_size=ACTION_SIZE
    )


@dataclass(frozen=True)
class ManipulationAdapter:
    benchmark: ManipulationTask
    data_dir: Path = Path("results/datasets/ogbench")
    tasks: tuple[int, ...] = TASKS
    action_size: int = ACTION_SIZE

    @property
    def name(self) -> str:
        return self.benchmark.dataset

    @property
    def environment(self) -> str:
        return self.benchmark.environment

    @property
    def observation_size(self) -> int:
        return self.benchmark.observation_size

    @property
    def action_limit(self) -> int:
        return self.benchmark.action_limit

    def success(self, observations: NDArray, goals: NDArray) -> NDArray:
        raise NotImplementedError

    def demonstrations(self, split: str) -> StateArchive:
        if split not in ("train", "val"):
            raise ValueError("Demonstrations come in 'train' and 'val'")
        suffix = "-val" if split == "val" else ""
        return _archive(
            Path(self.data_dir) / f"{self.benchmark.dataset}{suffix}.npz",
            self.observation_size,
        )

    def first_seed(self, split: str) -> int:
        return self.benchmark.seed_base + SEED_OFFSETS[split]

    def starts(self, split: str, repeats: int) -> list[tuple[int, int]]:
        first = self.first_seed(split)
        return [
            (task, seed)
            for task in self.tasks
            for seed in range(first, first + repeats)
        ]

    def episodes(self) -> ManipulationEpisodes:
        return ManipulationEpisodes(self.benchmark)
