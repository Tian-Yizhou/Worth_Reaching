# Environments and transfer

The active tasks use public state observations from OGBench play data. [Benchmark specifications](../src/worth_reaching/tasks/ogbench_manipulation/spec.py) · [Run commands](experiments.md) · [Evaluation protocol](architecture.md#evaluation)

| CLI environment | Dataset | Observation width | Action limit | Role |
| --- | --- | ---: | ---: | --- |
| `scene` | `scene-play-v0` | 40 | 750 | Test prerequisites and detours across five official goals |
| `cube-double` | `cube-double-play-v0` | 37 | 500 | Test transfer to continuous placement and multi-object manipulation |

Use the same planning logic in both environments. The adapter owns dimensions, task goals, resets and terminal success. Object slices, lock rules, hand-designed milestones and shortest paths may support evaluation diagnostics only. Existing training recipes use the terminal predicate to label archive examples. Disclose this when comparing with policies trained from observations alone.

Demonstrations use train and validation episodes. For deployment comparisons, use the adapter's development starts for diagnosis and freeze settings before drawing held-out starts. Historical test resets have already been examined. A new transfer claim needs an untouched evaluation set.

Earlier grid, route, maze and token benchmarks remain in the [historical record](latent-subgoal-research.md) and Git history. Their runners are no longer distributed. An additional transfer environment will be chosen before final evaluation.
