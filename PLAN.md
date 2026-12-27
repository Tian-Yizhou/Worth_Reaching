# Worth Reaching research plan

**Deliverable.** A planner that learns a small ordered instruction from unsegmented play and improves terminal success under a fixed action budget. It must work with history, a current observation, optional future anchors and a goal. A useful plan can include repeated changes to the same object, a temporary detour or no intermediate instructions. Both Scene and Cube Double count.

## Decision rule

Keep the strongest working system available. Compare on the same official tasks and starts. A candidate advances only with positive paired terminal effects in **both** environments against goal-only execution, the frozen play scorer and the incumbent route policy. Inspect every task including Scene Task 5. Do not trade away a task silently. Report intervals and variation across training seeds. An inconclusive pilot leaves the incumbent in place.

- **System comparison.** Replay the historical option planner with its original execution and switching, including the Scene window checkpoint, and the corresponding 48-dimensional route reference. Their action choices, training budgets and replanning differ. These comparisons measure end performance.
- **Mechanism comparison.** Hold the encoder, JEPA proposal, instruction pool, tracker, conditional flow, execution streams and budget fixed. Compare the offline critic, absolute outcome fitting and [paired route learning](docs/paired-routes.md) on the same pool. The last two share all extra training interactions. Use their difference to assess the contrast loss.
- **Offline and interactive claims are separate.** Never count extra training attempts as free offline evidence. The play-only arm is an independent deliverable. Treat all previous test results as historical. Freeze tasks, seeds, checkpoints, stopping and cost rules before any further test evaluation.

## Work in dependency order

1. **Recover the reference.** Keep the original policies runnable. Record manifests, checkpoint hashes, paired resets, costs and task outcomes. The server has both archived weights and later retrained controls. Keep their identities separate.
2. **Connect learning to execution.** Use JEPA to propose complete latent plans from play. At matched training histories execute an original, an omission, a replacement and a goal-only instruction. Learn a single whole-plan score from terminal outcomes. Compare after freezing the scorer. This is implemented in `wr paired-routes`. It updates the critic, leaving the generator and low-level policy fixed.
3. **Test generalization before increasing complexity.** The [held-out task check](docs/paired-routes.md#held-out-decisions) now reports both initial and history-conditioned decisions on tasks excluded from execution fitting. Withhold demonstration combinations while retaining their parts for a stronger test of recombination. Hold out whole episodes, including upstream encoder and executor fitting when making an unseen-data claim. Compare performance at reset and after a shared public history. Keep the same continuation rule in training and evaluation.
4. **Improve the planner only where the decision rule warrants it.** If independently replayed candidates can beat the reference but selection fails, fix selection under the same candidate distribution. If that headroom is absent, revise the play proposal or instruction interface. Compare against the incumbent under the same replanning cadence before attributing a difference to plan quality. Once reliable, distill the choice into the masked generator and test whether the extra scorer is still needed.
5. **Transfer across policies.** Evaluate a frozen policy with and without the planner. Start with GCIVL, then HIQL. Match any goal conversion and additional data. Report the effects of refitting separately.

## What stays fixed

Keep the frozen predictive encoder, bidirectional masked trajectory Transformer, state-space conditional flow and tracker. No manually specified intermediate predicates, monotone progress, mandatory next-hop labels, sum of subgoal values or product of edge scores. The planner sees only public histories, plans, goals and budget. The evaluator owns terminal outcomes and episode boundaries.

The [unified model](docs/architecture.md#unified-world-model-experiment), [endpoint compression](docs/architecture.md#sparse-completion), [local transfer](docs/transfer.md), [deletion](docs/experiments.md#paired-route-deletion) and [ranking](docs/experiments.md#test-route-ranking-and-candidate-coverage) experiments are diagnostics. Their proxy scores alone cannot promote a planner.

[Architecture](docs/architecture.md) · [Reproduction guide](docs/experiments.md) · [Earlier results](docs/latent-subgoal-research.md)
