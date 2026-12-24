"""OGBench Scene (`scene-play-v0`) behind the task interface.

Wraps the existing Scene code unchanged: the official success predicate on cube,
drawer, window and button states, with the shared manipulation archive, resets and
split seeds.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from worth_reaching.adapters.manipulation import ManipulationAdapter
from worth_reaching.tasks.ogbench_manipulation.spec import SCENE, ManipulationTask


@dataclass(frozen=True)
class SceneAdapter(ManipulationAdapter):
    benchmark: ManipulationTask = SCENE

    def success(self, observations: NDArray, goals: NDArray) -> NDArray[np.bool_]:
        from worth_reaching.evaluation.scene_reachability import scene_success

        return scene_success(np.asarray(observations), np.asarray(goals))
