# Worth Reaching

**Can a world model discover intermediate goals in latent space that substantially improve the probability of final task success?**

Worth Reaching studies this question for long-horizon tasks. The agent receives its observation history, a terminal goal and the remaining action budget. It learns from unsegmented trajectories and from its own attempts; no one defines the intermediate goals or the test for reaching them.

[Setup](#setup) · [Quick start](#quick-start) · [Results](#results) · [Architecture](#architecture) · [Experiment guide](docs/experiments.md)

## Approach

What to reach is decided in an abstract latent; how to reach it is generated in the real state space. [Method](docs/latent-subgoal-research.md#the-method)

1. **An abstract latent of what decides success.** The encoder is trained as in JEPA to predict the representations of masked future states, with outcome supervision from the task's own success test and with invariance between states the test cannot tell apart, within and across episodes. A point in this latent is a region of real states, such as "the cube is in the drawer" in any pose.
2. **A chain of subgoals chosen for final success.** A masked completion in the abstract latent proposes candidate regions from the history, the goal and the budget. A budget-conditioned option value `Q(h, g, z, k, b)`, learned with semi-Markov backups on terminal success minus a time cost, chooses the region and how long to pursue it. The encoded terminal goal is always a candidate, so direct pursuit is the lower bound.
3. **A realization in the real state space.** A flow generates keyframes from the current state into the chosen region, one feasible way of achieving it, and is regenerated every 16 steps.
4. **An executor in the real state space.** A tracker follows the keyframes. It is never asked to reach an abstract latent.
5. **Revise and replan.** Online rounds correct the value with the agent's own outcomes, and the planner switches subgoals during execution when the value drops, the duration runs out or the observation leaves the predicted path.

Handing a region or a generated latent directly to an executor failed in Scene, which is why the region is realized in the state space first. The earlier option planner, in which one executor pursues sampled latents directly, remains in the code for Maze2D, BabyAI and Craftax and as an ablation. [Research plan](docs/latent-subgoal-research.md) · [Model architecture](docs/model_architecture.md) · [Implementation plan](PLAN.md)

## Setup

Use Python 3.12 or later and uv. From the repository root, install the package and its `wr` command. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv sync --locked --no-dev
```

To install experiment dependencies, rerun the sync command with the extras for your task. For training, include `training-cpu` or `training` for CUDA on Linux. The command below sets up PointMaze with CPU training. [Experiment extras](docs/experiments.md#choose-a-workflow) · [Compute configuration](docs/experiments.md#compute-devices)

```bash
uv sync --locked --no-dev --extra training-cpu --extra pointmaze
```

## Quick start

The command format is `uv run --no-sync wr COMMAND [OPTIONS]`. Use `--help` to list the available commands and inspect their options.

```bash
uv run --no-sync wr --help
uv run --no-sync wr pointmaze-latent --help
```

Choose an experiment below for its data preparation and run commands.

## Results

OGBench `scene-play-v0` with state observations, on the five official evaluation tasks. Each training seed is evaluated on 100 held-out test resets per task after settings were frozen on development resets. The table reports the mean ± standard deviation of five-task success over 8 seeds. [Record](docs/latent-subgoal-research.md#12-realign-the-planner-with-the-method)

| Method | Five-task success (%) |
| --- | --- |
| GCBC / QRL / CRL / HIQL / GCIVL / GCIQL (OGBench, published) | 5 / 5 / 19 / 38 / 42 / 51 |
| Our GCIVL executor, direct pursuit of the goal | 45.5 ± 4.6 |
| Planner with the offline value (same data as the published methods) | 82.6 ± 4.8 |
| Planner after three online rounds (about 2M extra environment steps per seed) | 91.2 ± 2.5 |

The offline planner is weakest on Task 5 (38%). The online planner uses environment interaction that the published offline methods do not.

## Experiments

| Task | What you can test |
| --- | --- |
| [Dependency grid](docs/experiments.md#compare-ordered-targets-in-the-dependency-grid) | Measure the effect of target order and goal switches, then [compare learned selection](docs/experiments.md#learn-to-select-a-goal-from-terminal-outcomes) on latent and replay proposals. |
| [Budgeted routes](docs/experiments.md#compose-latent-goals-under-action-budgets) | Compare latent goal composition and replay across budgets in a stochastic task with several routes to the same endpoint. |
| [Selector comparison](docs/experiments.md#compare-selectors-on-matched-attempts) | Fit and compare selectors on a shared bank of matched attempts. |
| [Maze2D / PointMaze](docs/experiments.md#run-the-diffuser-maze2d-pilots) | Train latent completion in U-Maze, Medium and Large, [plan with latent options](docs/experiments.md#plan-with-latent-options-in-maze2d) against direct tracking and a shortest-path oracle, and [test frozen energy](docs/experiments.md#test-latent-energy-against-terminal-success) against terminal success. |
| [OGBench Scene](docs/experiments.md#run-state-based-ogbench-scene) | The main line: qualify a goal-conditioned executor on the official state-based goals, [plan with abstract regions realized in the state space](docs/experiments.md#plan-with-two-modules) and [evaluate on the test split](docs/experiments.md#evaluate-the-method-on-the-scene-test-split). |
| [BabyAI and Craftax](docs/experiments.md#plan-with-tokenized-observations-in-babyai-and-craftax) | The option planner with tokenized observations. |

## Architecture

The Python package lives under `src/worth_reaching/`. Task adapters supply observations, actions, and terminal goal formats. Shared models learn from those inputs, and planners turn model predictions into goals for a task controller. The evaluator controls simulator resets and measures outcomes from matched starts.

| Module | Responsibility |
| --- | --- |
| [`tasks/`](src/worth_reaching/tasks) | Own simulator adapters, task definitions, dataset loaders, and task-specific experiment code and scripts. |
| [`models/`](src/worth_reaching/models) | Encode observations, predict masked latent states, sample latent futures and state-space keyframes, fit executors and option values, and train or restore weights. |
| [`data/`](src/worth_reaching/data) | Define shared trajectory and window formats, read OGBench state archives, and record experiment artifacts. |
| [`planning/`](src/worth_reaching/planning) | Choose, pursue and interrupt subgoals with a budget-conditioned value, follow realized state-space keyframes, and pursue declared goals in the controlled tasks. |
| [`evaluation/`](src/worth_reaching/evaluation) | Run closed-loop and option-planner comparisons, correct the value online, compare matched attempts, and score final success. |
| [`cli.py`](src/worth_reaching/cli.py), [`recipes.py`](src/worth_reaching/recipes.py), [`compute.py`](src/worth_reaching/compute.py) | Dispatch `wr` commands, resolve model settings, and select compute devices. |
| [`configs/`](configs) | Store TOML task, model, and compute settings. |

[Interface details](docs/architecture.md) · [Model configuration](docs/experiments.md#configure-a-completion-model) · [Contributing](CONTRIBUTING.md)
