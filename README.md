# Worth Reaching

Which intermediate goals from unsegmented play help an agent finish a task within its action budget?

We study a specific intervention. Give a frozen executor an ordered route, then remove one instruction and replay from the same start. The difference in terminal success measures how much that instruction helped this executor. A robot may still visit the omitted state on its own.

## Research direction

| Stage | Question | Current status |
| --- | --- | --- |
| 1. Representation | Can JEPA expose useful changes in play? | Predictive encoders and change candidates exist. The role of success supervision remains open. |
| 2. Contribution | Does removing a proposed subgoal hurt success? | [Paired route deletion](docs/experiments.md#paired-route-deletion) is available on development resets. |
| 3. Planning | Which ordered subset should we pursue now? | Existing reachability and option planners provide comparisons. A contribution-based planner is planned. |
| 4. Transfer | Does the same planner help other policies? | GCIVL infrastructure exists. HIQL integration is planned. |

[Milestones and decision criteria](PLAN.md) · [Architecture and estimand](docs/architecture.md) · [Environments](docs/experiment_env.md) · [Reproduction guide](docs/experiments.md)

## Setup

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root, install CPU training and OGBench dependencies. On a Linux CUDA host use `training` in place of `training-cpu`.

```bash
uv sync --locked --group dev --extra training-cpu --extra ogbench
uv run --no-sync wr --help
uv run --no-sync pytest tests/integration/test_route.py tests/integration/test_key_chain.py tests/integration/test_deletion.py
```

## What runs today

The [Scene and Cube Double recipes](docs/experiments.md) train a goal-conditioned executor, learn latent regions, then evaluate options or chains of key changes. The `key-chain` reference extracts record increases in estimated reachability. That rule supplies a hypothesis about useful changes. Use `wr route-deletion` to measure the effect of supplying each instruction.

```python
from worth_reaching.planning.route import Route

route = Route(goal="finish", intermediates=("a", "b", "c"))
assert route.without(1, 2).targets == ("a", "c", "finish")
assert route.without(0, 3).targets == ("finish",)
```

## Earlier evidence

In the [Scene evaluation](docs/latent-subgoal-research.md), mean success across five tasks was 45.5 ± 4.6% for direct execution and 82.6 ± 4.8% for the offline option planner (eight seeds, 100 test starts per task and seed). These results motivate studying subgoals. They do not isolate JEPA, measure deletion effects or establish transfer to Cube Double. Keep online results separate.

See [Contributing](CONTRIBUTING.md) for the review workflow.
