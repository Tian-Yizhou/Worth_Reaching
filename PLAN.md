# Implementation plan

Learn to find intermediate goals that improve final task success. What to reach is decided in an abstract latent that keeps only what decides success, where a subgoal is a region of states; how to reach it is generated in the real state space and followed by an executor there. At deployment, the planner receives a public observation and action history, a terminal goal and the remaining action budget. [Method](docs/latent-subgoal-research.md#the-method)

## Central claim

**Subgoals worth reaching are regions of what decides success, chosen as a chain for final success and realized in the real state space.** An abstract latent, trained with the task's success test and invariance between states it cannot tell apart, makes each subgoal a region of states. One budget-conditioned value, corrected with the agent's own outcomes, chooses the chain of regions, with the terminal goal always competing, and decides when to switch. A generative model turns the next region into a state-space trajectory that an executor follows. The earlier claim, that a latent goal means what happens when one executor pursues it for at most `k` actions with no decoder target or arrival test, describes the current option planner; (A) to (C) below keep it.

| Part | Role in the paper |
| --- | --- |
| **(A) Latent goals as options** | A latent goal is defined by its outcomes under execution, with no decoder target, arrival test or replanning schedule. |
| **(C) Budget-conditioned option value** | The value of the method. Semi-Markov expectile backups on hindsight options, bounded to the returns possible, then online correction with the executor's attempts. |
| **(B) Plausibility is not value, and the budget changes the choice** | Supporting findings from the controlled tasks, E1 and the time-cost sweep. |
| **(D) Regions decide what, the state space decides how** | The method (restated 2026-12-09). An abstract latent shaped by the success test, where a subgoal is a region of states the test cannot tell apart; a chain of regions chosen for final success; a generated state-space trajectory into the next region, followed by a state-space executor; revision and replanning from (C). Parts 1, 2 and 5 are implemented; the realization and the state-space executor are next. [Method](docs/latent-subgoal-research.md#the-method) |

Every component has a precedent: Director, HIQL, SAGE and HWM propose latent subgoals for latent-conditioned executors, HiTS attaches durations to subgoals, TDM and horizon-aware C-Learning learn horizon-conditioned values, and options with interruption go back to Sutton, Precup and Singh. FF-JEPA and HDFlow (2026) generate latent subgoal sequences, and Decision Diffuser follows generated state trajectories with inverse dynamics. The contribution is the combination: subgoals that are regions defined by success equivalence, realized in the state space before execution, chosen as a chain for final success by one value under the global budget with the terminal goal always competing, and revised from the agent's own outcomes. (A) to (C) are the earlier claims and stay. [Method](docs/latent-subgoal-research.md#the-method) · [Positioning against prior work](docs/latent-subgoal-research.md#positioning-against-prior-work)

## Method components

| Component | Design | Status |
| --- | --- | --- |
| World model | Masked completion predicts latents at query offsets from the history, terminal condition and budget, on a frozen encoder: the predictive Transformer encoder (JEPA with outcome supervision) in current runs, a reconstruction codec in the earlier MLP runs; a residual flow samples several futures per offset. | Implemented. Offsets are fixed fractions of the span; geometric offsets are planned. |
| Latent-goal executor | GCIVL with frozen encodings of archive observations as goals. | Implemented for Maze2D and Scene. |
| Abstract world model | JEPA with outcome supervision and invariance between states the success test cannot tell apart, within and across episodes (`--abstract`, `--abstract-across-draws`); proposals and values live in it. | Implemented for Scene and the tokenized tasks; cross-episode pairs for Scene and BabyAI. |
| Realization | A generative model of real state trajectories, conditioned on the history and a region, ending in a state whose abstract encoding lies in the region. | Next. Two substitutes are kept as ablations: full-latent waypoints (path model) and abstract goals given directly to a GCIVL executor (`--region-executor`). |
| State-space executor | Follows the generated trajectory: inverse dynamics, a tracker or a near-goal policy, by task. | Next. |
| Option value `Q(h, g, z, k, b, λ)` | Hindsight options from the archive, in-sample semi-Markov expectile backups clipped to the returns possible, time cost as an input, bootstrap-masked heads. | Implemented (`models/option_value.py`). |
| Online correction | Rounds of the planner on training resets with exploration over proposal budgets, plus uninterrupted goal pursuit on every reset; the value keeps training on the executor's attempts. | Implemented for Maze2D, Scene and the tokenized tasks; goal pursuit added after the first full run. Current runs add a goal head `G` fitted on goal-pursuit outcomes and fit `V` by policy iteration on the greedy planner's own returns (`--continuation policy`), with restored trials during training only. |
| Option planner | Candidates at every query offset under the remaining and shorter budgets plus the encoded goal; switching among cached candidates on the ensemble spread; sampling again on duration, value drop or latent surprise. With `floor`, the goal is the default and a candidate replaces it only by a margin that held-out heads confirm. | Implemented (`planning/options.py`). |

## Completed evidence

| Study | Result | Record |
| --- | --- | --- |
| Dependency grid benchmark | On 16 development layouts, swapping the goal reversed the ranking of the two lane-specific ordered targets on every layout. The goal-matched order succeeded on 511 of 512 attempts, the reversed order on 199 and local direct tracking on 112. | [Benchmark](docs/latent-subgoal-research.md#1-establish-a-controlled-multi-stage-benchmark) |
| Frozen energy versus uniform choice | Minimum flow energy and uniform selection were within noise on development layouts for both model seeds. Reference-selected flow candidates reached 46.5% and 62.5%, so the pool contained useful targets that the frozen score missed. | [Development comparison](docs/latent-subgoal-research.md#2-separate-discovery-selection-and-execution) |
| Outcome selection on test layouts | Outcome scoring with hand-designed features raised two-stage latent success over minimum energy by 18.75 and 25.00 points for the two model seeds, with intervals [6.25, 34.38] and [9.38, 43.75]. | [Confirmation](docs/latent-subgoal-research.md#2-separate-discovery-selection-and-execution) |
| Budgeted route composition on test worlds | At four actions, composition reached 93.16% against 84.38% for joint samples, single targets and replay, a gain of 8.79 points [1.17, 16.80]. Composition confirmed 12 low-support paths per seed, and the selected route changed with the budget on 8 of 8 worlds. | [Confirmation](docs/latent-subgoal-research.md#3-compose-alternative-routes-under-a-budget) |
| E1 region goals against point goals | Region goals did not beat point goals in the grid, Maze2D or Scene. In Maze2D, decoded targets from larger world models reached 1.00 in Medium against 0.58 for direct tracking, but every model arm first succeeded near the action limit, which is the ablation without a time cost. In Scene, unselected targets lowered Tasks 2 and 3 from 0.625 to at most 0.05. | [E1 results](docs/latent-subgoal-research.md#4-compare-region-goals-with-decoded-point-goals) |
| E2 option planner in Maze2D (seed 7 probe) | With bounded backups, online correction and shorter-budget proposals, the planner reached 1.00 in Medium (first success at step 148 against 181 for direct latent pursuit) and 0.91 in Large (0.45 direct latent, 0.48 direct, 1.00 oracle). Either change alone was weaker; removing interruption cost 0.13 in Large. | [Option value](docs/latent-subgoal-research.md#5-learn-budget-conditioned-option-value-in-latent-space) |
| E2 full development run | Maze2D Large: 1.00 on three seeds against 0.48 direct, 0.57 direct latent and 1.00 oracle, mostly from shorter-budget proposals; Medium at ceiling. Scene: 0.42 against 0.34 direct, with Task 5 from 0.00 to 0.31 and Task 4 from 0.10 to 0.34, but Tasks 2 and 3 from 0.63 to about 0.52 because the value underrated the goal candidate and chose it in 2% of decisions. | [Option value](docs/latent-subgoal-research.md#5-learn-budget-conditioned-option-value-in-latent-space), [Scene](docs/latent-subgoal-research.md#6-run-the-option-planner-in-scene) |
| Scene executor | A GCIVL executor trained for 1M updates reached 0.41 over the five tasks on 20 development starts per task and two seeds, in line with OGBench's GCIVL. Tasks 4 and 5 stayed at 0.10 and 0.00. | [Executor protocol](docs/experiments.md#qualify-a-value-based-scene-executor) |

## Paper experiments by priority

**P0** experiments are required for the submission. **P1** experiments strengthen specific claims. **P2** work is optional or deferred to later papers.

| Priority | Work | Completion evidence |
| --- | --- | --- |
| P0 · Realign with the method | Done: the abstract latent (within and across episodes). Next: the state-space realization and executor, screened by region reach from restored development states; then the subgoal chain with realization against direct pursuit and the one-module planner; then the ablations that test (D): region to the executor directly, full-latent waypoints, point subgoals, imitation-only subgoals. Screen each with one seed and about two hours. | Region reach clearly above direct pursuit of the exact future (0.41 in Scene), then terminal success at or above direct pursuit. [Plan](docs/latent-subgoal-research.md#12-realign-the-planner-with-the-method) |
| P0 · E2 Option planner in Maze2D | Medium and Large on three world-model seeds: offline and corrected values with and without shorter-budget proposals, time costs 0 and 0.001, and ablations of the goal candidate, interruption and the chosen duration. | Paired success and first success step against direct execution, direct latent pursuit and the oracle on every seed, with `Q` bounded. [Protocol](docs/latent-subgoal-research.md#5-learn-budget-conditioned-option-value-in-latent-space) |
| P0 · E2 Option planner in Scene | Tasks 2 to 5 on four world-model seeds with the same arms except the oracle. | At or above direct execution on Tasks 2 and 3 on every seed, and a gain on Tasks 4 and 5. [Protocol](docs/latent-subgoal-research.md#6-run-the-option-planner-in-scene) |
| P0 · Interactions | Success against online attempts, with matched-step baselines: more demonstrations, and executor fine-tuning toward the terminal goal. | A learning curve per task and the step budget at which the baselines catch up, if they do. |
| P0 · Baselines and ablations | OGBench Scene on all five tasks against the published results, then accepted benchmarks where subgoals matter. HIQL, likelihood-based selection in the style of DSP and Diffuser in Maze2D. Ablate budget conditioning, use a HiTS-style discounted high level and fixed-interval replanning. | Paired success by method and budget. [Diffuser and HIQL](docs/latent-subgoal-research.md#7-compare-with-diffuser-and-hiql-in-maze2d) |
| P1 · Geometric offsets | Retrain the world models with offsets growing geometrically up to the remaining budget. | Success, first success step and the share of choices from shorter-budget proposals against fraction offsets. |
| P1 · Supervision sources | On a shared bank, the option value against HDFlow-style trajectory energy, a HECRL-style reachability filter, arrival only, route length and endpoint distance. | Paired success with world-bootstrap intervals and a disagreement analysis. [Protocol](docs/latent-subgoal-research.md#8-compare-supervision-sources-on-a-shared-bank) |
| P1 · Depth, representation and coverage | Three and four prerequisites in the dependency grid, a predictive encoder shaped by outcomes, and route coverage of 0%, 5% and 20% with new topologies. | [Depth](docs/latent-subgoal-research.md#9-scale-to-deeper-tasks) · [Representation](docs/latent-subgoal-research.md#10-shape-the-representation-by-outcomes) · [Coverage](docs/latent-subgoal-research.md#11-vary-demonstration-coverage) |
| P2 | Update the proposer from attempt outcomes with weighted flow training or Flow-GRPO. Compare with HDFlow's published visual AntMaze results. Use Craftax for a compound stochastic objective and goal transfer. | Reported separately from the main claim. |

Run each study on development resets first and freeze its settings before the test split.

## Experiment infrastructure

The paper uses these public entry points.

| Command | Role |
| --- | --- |
| `wr dependency-grid`, `wr dependency-grid-latent` | Benchmark checks, latent proposals, frozen energy, and outcome selection with `--selector-repeats`. [Grid protocol](docs/experiments.md#compare-ordered-targets-in-the-dependency-grid) |
| `wr budget-routes` | Budget-conditioned composition, fixed-pool route changes, rare-path confirmation and suffix replanning. [Routes protocol](docs/experiments.md#compose-latent-goals-under-action-budgets) |
| `wr attempt-compare` | Selector comparison on `shared_attempts_v1` banks. The base for the supervision-source comparison. [Selector comparison](docs/experiments.md#compare-selectors-on-matched-attempts) |
| `wr scene-latent`, `wr scene-evaluate`, `wr scene-reachability`, `wr scene-executor`, `wr scene-regions`, `wr scene-options` | Scene training, terminal evaluation, executor qualification, closed-loop E1 and the option planner. [Scene protocol](docs/experiments.md#run-state-based-ogbench-scene) |
| `wr pointmaze-latent`, `wr pointmaze-latent-energy`, `wr pointmaze-regions`, `wr pointmaze-options` | Maze2D planning, budget sweeps, frozen-energy tests, closed-loop E1 and the option planner. [Maze2D protocol](docs/experiments.md#run-the-diffuser-maze2d-pilots) |

The shared masked trajectory completion model supplies the proposer for every task. It trains a public-history encoder and predictor to complete the hidden middle representations from both ends, then samples alternatives with residual flow matching. [Trajectory completion design](docs/trajectory-completion.md) · [Model configuration](docs/experiments.md#configure-a-completion-model)

Runners outside the paper's main line were removed: the old Craftax windows, KeyCorridor replay, the two-goal grid and its feedback training, AntMaze, Kuka stacking, OGBench Puzzle and the Maze2D first-target probe. Retrieve them from Git history if a follow-up needs them. Craftax-Classic and BabyAI pickup levels returned as tokenized tasks for the Transformer backbone. [Running experiments](docs/experiments.md) · [Environments](docs/experiment_env.md)

## Evaluation protocol

Keep training, development and test resets disjoint, and freeze settings on development resets before the test split. Compare methods on the same starts with paired differences, and share the world model, executor, budget and candidate count when isolating one component. Direct execution is the floor and a privileged planner the ceiling where one exists. Record environment interactions for training, online correction and evaluation separately, and give baselines the same interaction allowance when they can use it. In the controlled tasks, matched interventions from saved resets measure the true value of attempting a goal. [Architecture](docs/architecture.md) · [Running experiments](docs/experiments.md)
