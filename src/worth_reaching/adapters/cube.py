"""OGBench Cube Double (`cube-double-play-v0`) behind the task interface.

The success test is OGBench's: every cube within 4 cm of its own place in the goal.
The state observation stores each cube's position at ten times its offset from the
table centre, after 19 features of arm proprioception, with 9 features per cube.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from worth_reaching.adapters.manipulation import ManipulationAdapter
from worth_reaching.tasks.ogbench_manipulation.spec import (
    CUBE_DOUBLE,
    ManipulationTask,
)

PROPRIO, PER_CUBE = 19, 9
POSITION_SCALE, ARRIVAL_METERS = 10.0, 0.04


def cube_success(observations: NDArray, goals: NDArray, cubes: int) -> NDArray:
    observations, goals = np.asarray(observations), np.asarray(goals)
    reached = []
    for cube in range(cubes):
        place = slice(PROPRIO + PER_CUBE * cube, PROPRIO + PER_CUBE * cube + 3)
        distance = np.linalg.norm(observations[..., place] - goals[..., place], axis=-1)
        reached.append(distance <= ARRIVAL_METERS * POSITION_SCALE)
    return np.logical_and.reduce(reached)


@dataclass(frozen=True)
class CubeDoubleAdapter(ManipulationAdapter):
    benchmark: ManipulationTask = CUBE_DOUBLE

    def success(self, observations: NDArray, goals: NDArray) -> NDArray[np.bool_]:
        return cube_success(observations, goals, cubes=2)
