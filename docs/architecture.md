# Architecture for learning useful subgoals

[Research plan](../PLAN.md) · [Environment boundary](experiment_env.md) · [Reference networks](model_architecture.md)

## Question and estimand

Let h be public observation and action history, g the terminal goal, B the remaining primitive actions and C an ordered tuple of intermediate targets. Fix executor π, the goal conversion procedure and a continuation policy ρ, including interruption and replanning. Define J as the probability that the task succeeds within B actions under that instruction.

For a contiguous span S of positions, measure

$$
\Delta_S(h,g,B,C;\pi,\rho) =
J_{\pi,\rho}(h,g,B,C) - J_{\pi,\rho}(h,g,B,C_{-S}).
$$

A positive value means that explicitly supplying those instructions helped. Removing an instruction leaves the agent free to pass through the state. Progress in the physical world, utility of an instruction and utility of an individual action are distinct quantities. A training demonstration shows only one continuation. Estimating both outcomes from that observation alone requires assumptions.

Effects depend on context. Two redundant instructions can each have zero effect while their joint deletion causes failure. Never sum individual effects as a route value without testing that assumption. If deletion changes the route, recompute any subsequent effects. Faster execution is a secondary outcome when both routes succeed.

## Data flow

```text
Unsegmented training episodes
    -> predictive encoder and candidate detector
    -> ordered targets and offline training examples

Public history + terminal goal + remaining actions
    -> candidate routes -> whole-route score -> chosen route
    -> executor-specific goal conversion -> frozen controller -> action
    <- next public observation

Evaluator -> matched resets, route interventions, outcomes and accounting
```

| Boundary | Contract | Implementation status |
| --- | --- | --- |
| Task | Adapter supplies demonstrations, dimensions, terminal predicate and evaluation episodes. Only public inputs cross into decisions. | [TaskAdapter](../src/worth_reaching/adapters/base.py), Scene and Cube Double |
| Representation | Produce latent targets and preserve ordering. Future observations can supply training targets only. | [Predictive completion](../src/worth_reaching/models/continuous_completion.py), [Same](../src/worth_reaching/models/same.py) |
| Instruction | Store intermediate targets in order and keep the terminal target separate. No episode ID, label, future action or simulator state belongs in a policy target. | [Route](../src/worth_reaching/planning/route.py), used in [key-chain decisions](../src/worth_reaching/planning/key_chain.py) |
| Scoring | Estimate terminal success for a whole route under a given budget and executor. Compare paired routes to estimate deletion effects. | [ReachNet and ChainValue](../src/worth_reaching/models/key_chain.py) are demonstration baselines. First-decision deletion effects can be measured in development. |
| Planning | Generate candidates from public context. Include direct pursuit explicitly in the proposed planner. Preserve ordering and allow different lengths. | [Options](../src/worth_reaching/planning/options.py) and key-chain are references. Key-chain proposes direct pursuit only when a sampled chain reduces to it. |
| Execution | Convert targets into the policy's native format. Keep the interface, weights and cadence fixed within each comparison. | [Route executor](../src/worth_reaching/models/route_executor.py) and [GCIVL](../src/worth_reaching/models/gcivl.py) exist. HIQL is future work. |
| Measurement | Own the reset seeds, random streams, interventions, labels and aggregation. | Existing [evaluation runners](../src/worth_reaching/evaluation/) support baselines. [Route deletion](experiments.md#paired-route-deletion) measures paired effects. |

### Route semantics

`Route(goal, intermediates)` stores a tuple with no padding or assigned durations. `targets` appends the terminal goal for execution. `without(i, j)` removes exactly the nonempty half-open interval [i, j), including repeated target values by position. A direct route has no intermediates. Array payloads are shared and treated as read-only. Keep mutable controller state separate for every rollout.

The current chain model uses a fixed slot tensor and a normalized budget. Its adapter still cuts duplicate points and goal padding before scoring. Keep model-specific limits, encodings and normalization at the model boundary. Log actual executed targets, including any truncation. In paired experiments reject routes beyond executor capacity before creating arms, so deleting one point cannot accidentally expose an extra target.

### Separate training signals

- Masked latent prediction models what is predictable. Terminal success supervision and cross-episode invariance add information. Record each source independently.
- The reachability baseline keeps record increases of P(state, goal). Its labels depend on sampled demonstration goals.
- [ProgressWeight](../src/worth_reaching/models/contribution.py) weights reference executor training with estimated progress per action. The older name `Contribution` remains importable.
- A proposed offline proxy can predict the value of providing context to an action model. Even perfectly predictable play may be useless. Only matched execution tests the effect on success. Never use development or test outcomes as training targets.

## Evaluation

1. Sample the first route once from the original reset. Freeze it before observing any outcome. Construct direct, full and deletion variants in the evaluator. Pair using task, seed, policy checkpoint and proposal draw. For later decisions, replay a common prefix and verify public history before intervention.
2. Start fresh episodes with identical reset seeds. Check identical start and goal. Preserve the same primitive-action budget, controller initialization, interruption rules and continuation policy. Couple independent per-stage random streams where doing so preserves each arm's distribution. Keep simulator snapshots outside deployment and test.
3. Count every attempt including abandoned targets, timeouts and success on the last action. Report final success, first success step, decisions, calls and interaction counts by arm. Distinguish the direct instruction control under shared replanning from a direct-only policy that never replans.
4. Aggregate paired differences by start, average tasks equally and report uncertainty over starts and training seeds separately. Selection and evaluation of a best candidate must use independent repeats. Record failures and missing pairs.
5. Separate train demonstrations, validation, development resets and untouched final evaluation. Report offline and online data budgets individually. Match the task predicate access, compute and training data when isolating a component.

## Reference experiment boundary

The [evaluator](../src/worth_reaching/evaluation/deletion.py) supplies intermediate instructions only on the first decision. A separate unmodified replay verifies that this injection preserves execution. Existing training and checkpoint schemas remain available.
