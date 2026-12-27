# Research plan

**Hypothesis.** An ordered subset of intermediate goals inferred from play improves terminal success over direct execution and matched alternatives across tasks and executors. All four stages below test parts of this hypothesis. The main experiment is [goal-conditioned masked trajectory completion](docs/experiments.md#train-and-evaluate-trajectory-jepa). Execution determines whether predicted alternatives help.

[Architecture](docs/architecture.md) · [Reference experiments](docs/experiments.md) · [Historical evidence](docs/latent-subgoal-research.md)

## 1. Distinguish state changes from useful instructions

Reuse the predictive encoder and learned change detector. Record ordered candidates, their source episodes and the representation checkpoint. Hold the proposal count fixed. Compare equal-time sampling, a matched encoder without masked prediction and JEPA with and without terminal supervision. Audit training signals downstream as well.

**Decision.** Attribute gains to JEPA only if the matched ablation supports that claim. Candidate coverage and reconstruction accuracy alone cannot establish usefulness. Revisit candidate generation if no sampled route helps even under evaluation-only selection with independent repeats.

## 2. Discover useful changes by completing a plan

Train on unsegmented play. Condition a predictor with access to both sides of the gap on past observations and actions, current latent state, visible future instructions, final goal and remaining budget. Allow different gap lengths and predict missing representations. Sample alternatives and teach the proposal to favor fills that score well as part of the complete route. Include a zero-length gap. A valuable detour can be longer than a distracting route.

**First implementation.** The [model](src/worth_reaching/models/trajectory_jepa.py) uses frozen encoder targets, a length head, masked regression, a conditional flow and an independent whole-route critic. The guidance step compares alternative subsequences of the observed gap. These edits provide a restricted set of on-data targets. The flow can propose new latents at deployment.

**Decision.** Compare prediction errors under history, suffix and goal swaps. Check the critic on held-out episodes and compare guided training to imitation with matched critic weights. Require execution evidence before concluding that the model ignores play. Retain [paired deletion](docs/experiments.md#paired-route-deletion) as a diagnostic for the reference planner. Treat any extra environment supervision as a separate experiment.

### Which changes should become targets?

[Endpoint prediction](docs/architecture.md#sparse-completion) tests whether a small subset of changes explains the end of a play window. Compare it with all candidates and a random subset of the same length. A transient prerequisite can vanish from the final state. If every demonstration contains it, the data can be consistent with both a necessary step and an incidental one.

**Next check.** Separate hidden events from events that never occurred. Use naturally varying play and the outcomes actually observed. Test whether genuine ordered sequences predict held-out outcomes better than matched order swaps, including contexts in which the preferred continuation changes. Treat a synthetic edit as an evaluation query. It has no observed outcome until executed. Require the same executor and paired terminal effects for claims about useful instructions.

### Can parts of a plan come from different demonstrations?

[Transfer local changes](docs/transfer.md) between contexts with the encoder and executor fixed. Measure retrieval coverage, then execute matched full and partial donor states. Compare against goal-only execution, completion and a hybrid. Check both orders under the same budget before attributing any gain to sequencing.

## 3. Plan over variable-length routes

First [check ranking and candidate coverage](docs/experiments.md#test-route-ranking-and-candidate-coverage) on a frozen candidate pool including direct pursuit. Then vary generation with scorer and compute held fixed. Compare with the reachability baseline and equal-length random routes. Test goal swaps and changes in remaining budget. A later planner may replan, but initial deletion measurements must use a common continuation rule.

**Decision.** Require a paired gain in terminal success and inspect per-task regressions on both development environments before advancing the generality claim. If scores improve only on demonstration structure, diagnose proposal coverage, scoring and execution separately.

### What to predict

Keep [primitive-action prediction](docs/architecture.md#unified-world-model-experiment) as a diagnostic. Focus JEPA on sparse changes that matter for the goal. Leave detailed state trajectories to the conditional flow executor and primitive actions to its tracker.

For the next comparison, fix the history, current state, budget, goal and intended suffix. Can the model rank an empty gap and alternative fills by terminal success under the same executor? Use independent execution repeats to check the selected fill. Report the goal-only instruction separately when the suffix is nonempty. Masked reconstruction can reward predictable distractions, so require a paired execution gain before calling a change useful.

## 4. Transfer across executors

Compare each original policy with a version that consumes the same planner's instructions. Start with the existing GCIVL infrastructure, then add HIQL with its low-level weights and cadence frozen. Match any goal conversion or realization model in controls. Separate frozen transfer from refitting. Reserve another environment for later evaluation without tuning.

**Decision.** Report per-policy and per-task effects including losses. Predeclare the transfer criterion, checkpoints, untouched resets and seed list before test evaluation. Prior Scene test results are historical context.

## Shared evaluation rules

Use the [matched protocol](docs/architecture.md#evaluation) throughout. Record any deviation before interpreting a run. No algorithm is promoted on a structural proxy alone. Keep the historical runners usable for reproduction.
