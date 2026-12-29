# Architecture for learning useful subgoals

[Research plan](../PLAN.md) · [Environment boundary](experiment_env.md) · [Reference networks](model_architecture.md)

## Region graph

[Model](../src/worth_reaching/models/region_graph.py) · [Planner](../src/worth_reaching/planning/region_graph.py) · [Run](../src/worth_reaching/evaluation/region_graph.py) · `wr region-graph --help`

The planner learns from play which events are needed, and in what order. It does not imitate what one demonstration happened to do. It has four learned parts and a planner, none labelled by hand:

1. **Regions.** A region is a set of real states that the task's success test cannot tell apart, for example "lock open" with the arm anywhere. `RegionTest` learns this equivalence on pairs of frozen abstract latents. The success test labels demonstration pairs in training only.
2. **Region sequences.** Each demonstration becomes its first row followed by its settled key changes (`Same`), with any change the region test cannot tell from the last kept node merged. Play that changes nothing the success test reads, such as moving the arm, leaves no node.
3. **Edges.** `EdgeTest` learns which region can directly follow which. Positives are consecutive nodes of any demonstration; negatives are random pairs of nodes.
4. **Hops.** `HopValue` V(z, g) = -(1 - γ^h)/(1 - γ) learns the fewest region changes h from a region to a goal, by value iteration over the learned graph. Each backup takes the best of three successors, each counted only if the edge test says it directly follows: the demonstration's own next node, the goal itself, and a fixed-size random sample of nodes from all demonstrations. A detour taken in one demonstration is skipped when a node from another demonstration bypasses it. A change that every demonstration needed is kept, because no edge bypasses it. Training never enumerates pairs of regions.
5. **Chain.** From the current region, take a node of any demonstration that directly follows (edge test), lies in another region, and is closest to the goal. Repeat until the goal itself directly follows. A node that does not bring the goal at least half a change closer is never taken. When the goal directly follows, or no successor helps, the executor pursues the goal alone. The chain and the goal go to the frozen route executor. The planner decides again on reaching the next node, or when the next target is two changes away. Passing states, such as a cube held in the air, are not regions of the graph and do not trigger a replan.

**Region-mates across demonstrations.** A model fitted only on pairs from one demonstration learns "from my demonstration" instead of "in my region". Within one demonstration, everything the success test ignores (the arm, a cube's yaw) is also nearly unchanged, so it becomes a shortcut. In Cube Double this cut cross-demonstration recall of the region test to 0.49, and of the edge test on pairs differing in one cube to 0.01. `region_mates` therefore finds, for sampled rows and for every node, rows of *other* demonstrations in the same region, using the same success test on demonstration states. These region-mates add cross-demonstration positives to the region test, swap one end of edge positives, and replace half of the hop value's goals. With them, the Cube Double recalls became 0.998 and 0.65, and the estimated hops between cross-demonstration nodes that differ in one or two cubes became 1.2 and 3.1. Without them the estimates were 11 and 12.

Monte Carlo reach labels from one demonstration cannot do this. The goal is wherever that demonstration went, so every observed route counts as a success, and points from other demonstrations look unreachable. Value iteration over a shared region graph stitches demonstrations together and measures necessity instead of habit. Executor precision, such as placing a cube within 4 cm, belongs to the executor, which can be replaced without changing the planner.

## Whole-route learning from execution

[Paired route learning](paired-routes.md) keeps the generator and controller below fixed. It trains the existing joint critic on the terminal effects of alternative instructions under matched training histories, including omissions and replacements with a shared suffix. Its scores apply to fixed instructions. Revising the high-level plan mid-episode changes the continuation policy and requires a separate comparison.

## Trajectory completion

[Training and replay](experiments.md#train-and-evaluate-trajectory-jepa) · [Model](../src/worth_reaching/models/trajectory_jepa.py) · [Controller](../src/worth_reaching/planning/trajectory_jepa.py)

For context X = (history, current state, goal, remaining budget), write the partial plan as L, gap, R. Generate fills U from q(U | X, L, R). Compare V(X, L + U + R) across whole ordered alternatives, with + denoting concatenation. Setting L and R to empty gives initial planning. At a later decision the same operation can preserve a suffix, or leave all future targets open. No one-step reachability labels, graph enumeration or products of edge scores are needed.

1. **Play and context.** Encode unsegmented observations with the frozen predictive encoder. Use learned Same settlements as possible changes, with no running-maximum filter. Sample a current row with a full action limit left in the archive and choose a later candidate as hindsight goal. Fall back to the window endpoint if necessary. Up to four evenly spaced past state/action pairs include the episode start and latest transition. This bounded context can miss short events.
2. **Outcome.** Draw a budget independently, uniformly from one to the action limit. Replace a quarter of sampled goals with random archive candidates. Label each window by the terminal predicate anywhere in the next budgeted actions, including the last. An independent bidirectional Transformer reads the complete ordered candidate sequence and context. Train its single logit with binary cross entropy. Preserve identical middle tokens under goal replacement and avoid first-hit truncation in this model. A route records future changes in observed play, so this score estimates an association. It does not establish what a frozen robot would do under an intervention.
3. **Masked prediction.** Use successful hindsight windows for the generator. Omit changes at and after the first hit. Mask a contiguous span or the entire middle. Right-align the visible suffix and left-align the prefix for length prediction so padding cannot reveal the missing length. Train with categorical length loss, squared error on hidden frozen embeddings and flow matching from Gaussian noise centered on the detached prediction to the observed targets. Only the flow loss sees interpolated targets.
4. **Guidance.** During the second half of training, in half the proposal examples, score the observed fill, empty gap and two order-preserving random subsets jointly with the visible anchors. Distill the top fill and its length. The other examples retain the demonstration targets. Never assign synthetic edits the demonstration outcome. The critic has separate parameters, clipping and sampling streams.
5. **Planning.** Cover every feasible length including zero and allocate additional nonempty draws by the learned length distribution. Integrate the conditional flow for eight steps, clamping visible anchors. Score the entire route once per candidate. The supplied executor fits seven intermediates and the terminal target. On reaching the first point or settling in a changed state, compare unrestricted planning with filling before the remaining suffix. The frozen executor generates keyframes and the tracker emits primitive actions. The goal-only control has no intermediate instructions or high-level switches.

### Sparse completion

The [optional training stage](experiments.md#sparse-completion) reuses the route Transformer and latent readout. For a successful hindsight window, take the existing pre-hit candidates and compute consecutive normalized latent differences starting at the current state. Compute differences before hiding any of them. A retained change represents the original transition even when its predecessor is omitted. Neighboring differences can still carry information about omitted states.

1. Hide the endpoint token by replacing it with zeros. Predict its frozen embedding as a residual from the current state using history, budget and a chronologically packed subset of the differences. Sample a uniform retention probability per window and independently keep each difference at that probability. Minimize endpoint MSE. This extra training stage uses no primitive dynamics and adds no deployment parameters.
2. For each window, compare the empty and full inputs and four random permutations of candidate indices. Each permutation supplies a subset at each intermediate size by taking its first k indices and restoring chronological order. Score each subset jointly. Among sampled subsets with endpoint error at most that of the full input, choose the shortest, breaking ties by lower error. The seven-slot limit bounds the search. The selected subset can be empty.
3. Train the ordinary masked gap completion model on the corresponding **absolute latent states** in order. All arms start this stage from the same pretraining procedure. The length head, latent regression and proposal flow see the filtered targets. Disable value guidance. The critic always receives the original windows, including unsuccessful ones. Validation of completion still uses the original targets. At deployment the actual future is unavailable and the model generates its route from public context and intended anchors.

The endpoint is used to select training targets. Selected-subset error is optimistic by construction. Empty and full input errors on new episodes are independent of that search. Hiding an observed change preserves the recorded outcome, while actually skipping it can change the outcome. Predictive compression alone cannot establish which instructions the executor needs.

### Planning and execution

JEPA should infer sparse changes in latent space. The planning objective is the chance of terminal success within the budget under a fixed executor and continuation rule. Compare complete instructions, including any retained suffix. For example, omitting C from [C, D, E, F] leaves [D, E, F]. Sending [F] alone asks a different question. A hindsight observation of C in play provides a completion target, but says little about the effect of instructing the executor to pursue C.

The execution flow conditions on the current observation and the ordered instruction. It generates a concrete trajectory of public state keyframes. The tracker translates that trajectory into actions. This flow is distinct from the optional flow over latent proposals in the reference planner. Even [F] alone can produce a complex sequence of movements.

### What the architecture requires

For A → B → [gap] → D → E → F, the observation at B and the actions already taken are evidence. D and E are *intentions*. They can constrain the proposed gap even though no observations after B are available. F and the budget stay fixed across alternatives. Compare the empty gap, C1, C2 and longer fills as complete instructions. Only an empty gap with no other anchors means direct pursuit.

The two route Transformers solve different problems. The predictor needs access to both sides of the gap. The critic reads the complete instruction through its first token. With the current token order, a triangular causal mask would hide D and E from C and isolate the first token from the route. Bidirectional attention is one way to provide that access. Ordered inputs to a dense network or queries attending to visible conditions can also provide it. Neither JEPA nor the planning problem requires two three-layer Transformers. Separate parameters currently keep the critic identical in guided and imitation comparisons.

| Component | What to preserve | What to test or simplify |
| --- | --- | --- |
| Frozen encoder | A consistent latent space shared by goals, targets and executor | Freeze it for comparisons. Its predictive, outcome and invariance losses use different signals. Test each before attributing useful changes to JEPA. Runtime loads the abstract codec without rebuilding the previous region planner. |
| Same and dwell model | A way to sample ordered training targets | Settled changes may omit brief actions or retain irrelevant pauses. Compare equal-count time samples with the switching rule unchanged. Test switching separately. |
| Context and gap predictor | Public history, current state, budget, goal and any fixed future instructions | Four history samples and seven intermediate slots are implementation limits. Compare a small ordered predictor with the current attention stack using identical masks. |
| Length, regression and flow | Empty and nonempty fills, with alternatives where the future is ambiguous | Each length is already covered. The length head only allocates extra nonempty draws at inference. One draw per length skips that allocation but retains length training and flow. Compare regression alone before paying for eight flow steps. Match proposal counts and report compute. |
| Joint score and guidance | Compare ordered routes in the same context, including direct pursuit | The critic sees observed futures during training. First test ranking for the actual executor. Keep imitation as a control. Guidance can amplify an unreliable ranking. |
| Suffix repair and switching | Reconsider plans after public observations change | Compare initial instructions under a common continuation first. Replanning, a second pool of candidates and a different number of controller restarts can each change outcomes. |
| Route executor and tracker | A fixed mapping from an ordered instruction and current observations to actions | This executor samples 16 keyframes spaced eight actions apart, refreshes every 16 actions and tracks the next keyframe. It trained on evenly spaced targets. Check whether it responds to sparse or generated instructions before changing the planner. Keep these internals behind the executor interface. |

**[Two execution checks](experiments.md#test-route-ranking-and-candidate-coverage) come first.** Freeze the candidate pool per development start. Compare the top-ranked route to direct and matched random choices with the same budget, controller and continuation. Separately, measure whether any candidates help under independent selection and evaluation repeats. Include an equal-length content swap and a reversal of the same targets. A changed score measures sensitivity. Only paired rollouts can say whether the ordering helped. Report the goal-only policy without switches separately.

## Unified world model experiment

[Train and evaluate](experiments.md#unified-world-model) · [Predictor](../src/worth_reaching/models/unified_jepa.py) · [Imagined execution](../src/worth_reaching/planning/unified_jepa.py)

**Scope.** This diagnostic adds one-step observation prediction so a frozen tracker can run inside an imagined rollout. The main planner can delegate these details to the executor.

**Question.** Can one bidirectional Transformer infer missing intentions and also forecast what happens when a frozen controller acts on those intentions? This uses the shared-weight idea of [Masked Trajectory Models](https://arxiv.org/abs/2305.02968) and the action-conditioned latent prediction principle of [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985). In offline planning, the states reached during optimization can differ from the training distribution, a problem studied in [MOPO](https://arxiv.org/abs/2005.13239).

Keep the encoder and controller fixed. The model shares three attention layers, the state-action embedding, a missing token and the latent readout. It has two views of play.

1. **Completion.** Given the public history, current latent, goal, budget and visible instructions, hide a nonempty contiguous span or all intermediate points in successful hindsight examples. Regress the normalized frozen embeddings of the hidden points. At inference, fill each possible length once, preserving fixed anchors. The conditional mean can average incompatible futures. There is no learned length allocation, flow, critic or guidance inside this model.
2. **Dynamics.** Let x be the concatenation of the normalized frozen embedding and normalized public observation. Given only x and a primitive action, predict a change in x. The observation projection lets the existing tracker and keyframe generator act again. Use four consecutive recorded actions from an arbitrary episode segment, feeding each forecast into the next step. With D the per-feature training standard deviation of one-step changes, the loss is

$$
L=L_{gap}+\frac{1}{4}\sum_{k=1}^4
\frac{\operatorname{MSE}(e_{k,z},0)+\operatorname{MSE}(e_{k,o},0)}{k},
\qquad e_k=D^{-1}(\hat x_{t+k}-x_{t+k}).
$$

The initial state is observed once. Neither intention tokens nor future observations enter the transition. This first dynamics model assumes the public state suffices. Older history and a planned suffix affect proposals. The controller maps the complete route and simulated observations to actions, so its responses mediate the route's effects. A route can change the simulated future only through actions.

**Ranking.** For every controller draw, refresh keyframes every 16 actions, track the next keyframe and advance the learned dynamics through the remaining budget. Average the negative minimum normalized latent MSE to the terminal goal over draws. Include steps 1 through the last action. Even exact forecasts can rank instructions incorrectly by this score. A route that always narrowly misses can have a smaller mean minimum distance than one that often succeeds but sometimes fails by a large margin. Only controller randomness varies across draws. Errors in dynamics, public observation prediction and goal distance can all change the ranking. Always compare held-out rollouts against persistence and shuffled actions before interpreting execution.

## Secondary measurement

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
| Scoring | Estimate terminal success for a whole route under a given budget and executor. Compare paired routes to estimate deletion effects. | [TrajectoryJEPA](../src/worth_reaching/models/trajectory_jepa.py) estimates a play outcome. ReachNet and ChainValue are baselines. First-decision deletion effects can be measured in development. |
| Planning | Generate candidates from public context. Include direct pursuit explicitly in the proposed planner. Preserve ordering and allow different lengths. | [TrajectoryPolicy](../src/worth_reaching/planning/trajectory_jepa.py) always considers direct pursuit in its unrestricted pool. Options and key-chain are references. |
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

The [ranking evaluator](../src/worth_reaching/evaluation/ranking.py) freezes every first instruction for a full episode. Direct pursuit therefore has the same continuation rule as all other candidates. Only the keyframe generator receives updated state during planning within an episode. The tracker observes the state on each action. Separate controller draws for screening and evaluation share only the public reset and frozen candidates.

The [deletion evaluator](../src/worth_reaching/evaluation/deletion.py) supplies intermediate instructions only on the first decision. A separate unmodified replay verifies that this injection preserves execution. Existing training and checkpoint schemas remain available. The trajectory model uses its own offline value training and does not consume deletion outcomes.
