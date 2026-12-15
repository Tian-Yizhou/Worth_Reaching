"""State-based OGBench manipulation task identifiers and dimensions."""

from dataclasses import dataclass

TASKS = (1, 2, 3, 4, 5)
ACTION_SIZE = 5
SEED_OFFSETS = {"dev": 0, "train": 20000, "test": 40000}
"""Evaluation resets of each split start at these offsets from the task's seed base;
training resets (online rounds) lie between the development and test seeds."""


@dataclass(frozen=True, slots=True)
class ManipulationTask:
    family: str
    name: str
    observation_size: int
    action_limit: int
    seed_base: int

    @property
    def environment(self) -> str:
        return f"{self.name}-v0"

    @property
    def dataset(self) -> str:
        return f"{self.name}-play-v0"


SCENE = ManipulationTask("scene", "scene", 40, 750, 43001)
CUBE_DOUBLE = ManipulationTask("cube", "cube-double", 37, 500, 43001)
BENCHMARKS = {task.environment: task for task in (SCENE, CUBE_DOUBLE)}
"""Tasks by environment identifier, as run manifests record them."""
