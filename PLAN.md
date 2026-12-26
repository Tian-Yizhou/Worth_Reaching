# Research plan

**Hypothesis.** An ordered subset of intermediate goals inferred from play improves terminal success over direct execution and matched alternatives across tasks and executors. All four stages below test parts of this hypothesis. The immediate milestone is the measurement in stage 2.

[Architecture](docs/architecture.md) · [Reference experiments](docs/experiments.md) · [Historical evidence](docs/latent-subgoal-research.md)

## 1. Distinguish state changes from useful instructions

Reuse the predictive encoder and learned change detector. Record ordered candidates, their source episodes and the representation checkpoint. Hold the proposal count fixed. Compare equal-time sampling, a matched encoder without masked prediction and JEPA with and without terminal supervision. Audit training signals downstream as well.

**Decision.** Attribute gains to JEPA only if the matched ablation supports that claim. Candidate coverage and reconstruction accuracy alone cannot establish usefulness. Revisit candidate generation if no sampled route helps even under evaluation-only selection with independent repeats.

## 2. Measure the effect of deleting instructions

Run the [paired evaluation](docs/experiments.md#paired-route-deletion) at the first decision on development resets. Start with one frozen planner and executor. Save the proposed route before looking at outcomes. Reuse it for each arm.

| Arm | Question |
| --- | --- |
| Full route vs direct | Does any explicit guidance help? |
| Full route vs each single deletion | Which supplied instruction affects success? |
| Predicted most useful deletion vs uniform deletion | Does the estimator rank instructions at the same retained length? |
| Contiguous deletions | Can adjacent instructions substitute for one another? |

Version the records and save checkpoint IDs, original target order, span, start, goal identity, budget, streams, termination, first success, steps, calls and switches. Include every start in full vs direct. Report empty routes and singletons separately. Ranking requires at least two choices. Use the same eligibility rule for every compared estimator.

**First acceptance test.** Reproduce a paired episode through the public runner with an unchanged goal and budget. A no-op replay must match under deterministic execution. Verify final-action success, isolation of the evaluator and identical actions for an executor that ignores intermediates. Then run a small Scene and Cube pilot. No new training is needed for this test.

**Next experiment.** Fit an offline proxy using masked routes and held-out action prediction on disjoint training episodes. Compare against reachability and position controls. High predictability of play is a possible failure. Reject the proxy if removing its preferred points fails to hurt more than matched random removal. Report uncertain or conflicting results as such. Keep any learner trained on intervention outcomes in a separate online arm.

## 3. Plan over variable-length routes

First score a frozen candidate pool including direct pursuit. Then vary generation with scorer and compute held fixed. Compare with the reachability baseline and equal-length random routes. Test goal swaps and changes in remaining budget. A later planner may replan, but initial deletion measurements must use a common continuation rule.

**Decision.** Require a paired gain in terminal success and inspect per-task regressions on both development environments before advancing the generality claim. If scores improve only on demonstration structure, diagnose proposal coverage, scoring and execution separately.

## 4. Transfer across executors

Compare each original policy with a version that consumes the same planner's instructions. Start with the existing GCIVL infrastructure, then add HIQL with its low-level weights and cadence frozen. Match any goal conversion or realization model in controls. Separate frozen transfer from refitting. Reserve another environment for later evaluation without tuning.

**Decision.** Report per-policy and per-task effects including losses. Predeclare the transfer criterion, checkpoints, untouched resets and seed list before test evaluation. Prior Scene test results are historical context.

## Shared evaluation rules

Use the [matched protocol](docs/architecture.md#evaluation) throughout. Record any deviation before interpreting a run. No algorithm is promoted on a structural proxy alone. Keep the historical runners usable for reproduction.
