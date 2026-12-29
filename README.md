# Worth Reaching

**How can a world model learn task-relevant changes from unstructured play and complete the intervening trajectory most likely to achieve a goal, given the history, current state and partial future plan?**

At B after A, the planner may know that D and E must precede F. It fills the gap before D with zero or more latent targets. A single network scores each complete alternative conditioned on the history and remaining actions. Changing the intended suffix can change which route is worth taking.

## Research direction

| Stage | Question | Current status |
| --- | --- | --- |
| 1. Representation | Can JEPA expose useful changes in play? | Predictive encoders and change candidates exist. The role of success supervision remains open. |
| 2. Contribution | What belongs in a missing part of the plan? | [Masked latent prediction and value-guided completion](docs/architecture.md#trajectory-completion) are implemented. The [paired ranking check](docs/experiments.md#test-route-ranking-and-candidate-coverage) tests these scores against execution. |
| 3. Planning | Which ordered subset should we pursue now? | The planner compares direct pursuit, generated routes and repairs preserving the old suffix. |
| 4. Transfer | Does the same planner help other policies? | GCIVL infrastructure exists. HIQL integration is planned. |

[Milestones and decision criteria](PLAN.md) · [Architecture and estimand](docs/architecture.md) · [Environments](docs/experiment_env.md) · [Reproduction guide](docs/experiments.md)

## Setup

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root, install CPU training and OGBench dependencies. On a Linux CUDA host use `training` in place of `training-cpu`.

```bash
uv sync --locked --group dev --extra training-cpu --extra ogbench
uv run --no-sync wr --help
uv run --no-sync pytest
uv run --no-sync pytest -m slow
```

## What runs today

The [region graph](docs/architecture.md#region-graph) learns from offline play which key states a goal needs, in what order, and which of them contribute most to success within the budget. It learns which states are the same for success (regions), which key states can be reached from which with at most one change (precondition regions), the fastest demonstrated time for each change, and a budgeted success value by value iteration over all demonstrations. The planner chains, without a length limit, the reachable key states that are worth most, including ones that differ only in the arm's pose. `wr region-graph --source results/reach-abstract/<env>-7 --env <env> --out DIR` trains on one GPU. Then `--reuse DIR --eval-repeats 12` compares, under the same frozen executor, the goal alone (`direct`), the earlier hop planner (`graph`) and the budgeted planner (`time`, and `time-soft`, which weights options by reach probability instead of a 0.5 threshold). `wr region-trials` is a separate few-shot experiment that learns from executor trials.

[Paired route learning](docs/paired-routes.md) connects the play model to terminal outcomes from matched training attempts. Use `wr paired-routes --help` after training a trajectory prior. The experiment compares the play critic with two fits on identical extra interactions. The incumbent option planner remains available for end-to-end comparison. Use [held-out decisions](docs/paired-routes.md#held-out-decisions) to evaluate unseen interaction tasks at reset and after a shared history with fixed future anchors.

The main planner proposes sparse latent changes. Conditional flow matching generates state keyframes for the tracker. The [unified JEPA diagnostic](docs/experiments.md#unified-world-model) shares one bidirectional predictor across goal-conditioned infilling and action-conditioned dynamics. Use `wr unified-jepa --help` for offline training and `wr unified-eval --help` to compare generation and ranking separately. The original planner remains the reference.

The [sparse completion experiment](docs/experiments.md#sparse-completion) asks which changes help predict a hidden endpoint. Use `wr trajectory-jepa --change-targets predictive` with a frozen source. Compare with `random` at the same retained lengths and `full` with every sampled candidate. This opt-in study leaves the reference planner unchanged.

The [cross-trajectory experiment](docs/transfer.md) tests whether changes from different play episodes can be combined in a new scene. Use `wr transfer-eval` to compare copying, local edits, completion and their combination with the same frozen controller.

Run [trajectory JEPA](docs/experiments.md#train-and-evaluate-trajectory-jepa) with a frozen encoder and route executor. The model accepts latent states, public actions and the remaining fraction of the task budget.

```python
from pathlib import Path
from worth_reaching.models.trajectory_jepa import TrajectoryJEPA

model = TrajectoryJEPA.load(Path("results/trajectory-scene/trajectory.pt"))
# A, B, C1, C2, D, E and F are encoded observations from the same encoder.
history = [(A, action_at_A)]
plan = model.plan(history, B, F, 0.8, suffix=(D, E), seed=7)
targets = plan.best.targets
scores = model.score(history, B, F, 0.8, [(C1, D, E), (C2, D, E), (D, E), ()])
```

Use `wr route-ranking --help` to evaluate the first plan against direct pursuit and uniform selection, then test candidate coverage with independent execution repeats.

An empty gap preserves D and E. An empty route pursues F directly. The [key-chain and option baselines](docs/experiments.md) remain available. [Route deletion](docs/experiments.md#paired-route-deletion) measures the effect of explicitly supplying an instruction in the key-chain baseline.

## Earlier evidence

In the [Scene evaluation](docs/latent-subgoal-research.md), mean success across five tasks was 45.5 ± 4.6% for direct execution and 82.6 ± 4.8% for the offline option planner (eight seeds, 100 test starts per task and seed). These results motivate studying subgoals. They do not isolate JEPA, measure deletion effects or establish transfer to Cube Double. Keep online results separate.

See [Contributing](CONTRIBUTING.md) for the review workflow.
