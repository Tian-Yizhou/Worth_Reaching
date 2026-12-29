# Architecture for learning useful subgoals

[Research plan](../PLAN.md) · [Environment boundary](experiment_env.md) · [Reference networks](model_architecture.md)

## Region graph

[Model](../src/worth_reaching/models/region_graph.py) · [Planner](../src/worth_reaching/planning/region_graph.py) · [Run](../src/worth_reaching/evaluation/region_graph.py) · `wr region-graph --help`

The planner learns from play which events a goal needs, in what order, and which key states contribute most to reaching it within the budget. It uses offline play only, like the methods it is compared with, and no part is labelled by hand.

1. **Regions.** A region is a set of real states that the task's success test cannot tell apart, for example "lock open" with the arm anywhere. `RegionTest` learns this equivalence on frozen abstract latents. The success test labels demonstration pairs in training only.
2. **Key states.** Every settled key state of every demonstration (`Same`) is a node, including one that differs from the previous only in the arm's pose. Merging the nodes the region test cannot tell apart gives each demonstration's sequence of region changes. Play that moves nothing still costs time, so the value never prefers it.
3. **Reach.** `ReachTest` R(z, n) learns whether n can be reached from z with at most one region change. For a fixed n, {z : R(z, n)} is n's precondition region: the states from which n can be reached directly. For example, "cube B at A's place" can be reached from any state in which A's place is free. Positives are later nodes of a demonstration that are at most one change ahead. Negatives are nodes two or more changes ahead in the same demonstration, plus random nodes. Without the two-change negatives, the test learns only "consecutive versus random". The planner looks for the node closest to the goal, so it then picks exactly the rare pairs the test wrongly accepts: in Cube Double, 20–46% of planned edges moved two cubes at once.
4. **Duration.** `Duration` D(z, n) is a lower expectile (0.1) of the actions the demonstrations took for the same change, taken across all demonstrations. Play between changes only lengthens a demonstration, so the fastest instances are close to what the change needs. Step counts from single demonstrations include the play.
5. **Value.** `TimeValue` V(z, g, b) = E[γ^T 1(T ≤ b)] is the success of reaching g within the budget share b along the best demonstrated way. It is discounted per action (γ = 0.995), so the faster way wins among those that fit the budget. It is learned by value iteration over the nodes. A node in the goal's region succeeds. Otherwise the backup takes the best successor among the demonstration's next node, the goal itself and 64 random nodes. Each successor counts only if R accepts it, and it costs its duration in both budget and discount. Training never enumerates pairs.
6. **Chain.** From the current state, the options are the nodes it can reach directly (R), and the goal itself. Option n is worth γ^D V(n, g, b − D), with D = D(z, n) and zero if D exceeds the budget; the goal is worth γ^D(z, g). A node is an option only if its own value exceeds the current state's, which requires progress without a margin. The best option is taken, the budget falls by its duration, and the search continues from it. The chain ends when the goal is the best option or no option is worth anything. There is no length limit. A node reached in less than one action is the current state, not an option. With `soft`, an option's worth is multiplied by R's probability instead of requiring R ≥ 0.5.
7. **Execution.** The chain and the goal go to the frozen route executor, which reads the next eight points. The window slides as nodes are reached, so no node is dropped. A node in another region is reached when the region test says so. A node in the same region differs only in pose, and it counts as reached once its learned duration has passed. The planner decides again on reaching a node, or when the next node is two changes away by the hop value. Passing states, such as a cube held in the air, do not trigger a replan.

**Only demonstrated transitions (`observed` arm).** `ObservedPlanner` drops the reach test. A key state's successors are the next key states that demonstrations reached from its region, costed by the actions they took. The start and the goal join this graph through their five most likely region-mates. Dijkstra then finds the fastest path to the goal's region. It never plans an edge the data did not make, and in Cube Double no planned edge moved two cubes. It cannot generalize, though: random play rarely puts a cube exactly where a task needs it, so the fastest observed path composes several placements. Cube Double chains averaged 14 nodes, and success fell below goal-only execution (0.22 against 0.28). The learned reach test generalizes ("a cube can go to any free place") and still accepts some edges that move two cubes. It is the better trade-off so far.

**Region-mates across demonstrations.** A model fitted only on pairs from one demonstration learns "from my demonstration" instead of "in my region". Within one demonstration, everything the success test ignores (the arm, a cube's yaw) is also nearly unchanged, so it becomes a shortcut. `region_mates` therefore finds rows of *other* demonstrations in the same region, using the same success test on demonstration states. Every model above trains with them: one end of a pair, or a goal, is often swapped for a region-mate. In Cube Double this raised the cross-demonstration recall of the region test from 0.49 to 0.998.

The hop planner (`graph` arm) is the earlier version, kept for comparison. It counts region changes instead of time, requires half a change of progress per node, and excludes nodes in the current region. Monte Carlo reach labels from one demonstration cannot do any of this. The goal is wherever that demonstration went, so every observed route counts as a success, and points from other demonstrations look unreachable. Executor precision, such as placing a cube within 4 cm, belongs to the executor, which can be replaced without changing the planner.

### Few-shot: contribution from executor trials (online, not the main comparison)

[Model](../src/worth_reaching/models/success_value.py) · [Run](../src/worth_reaching/evaluation/region_trials.py) · `wr region-trials --help`

Hops measure structure: which changes a goal needs. They cannot tell which of several valid next targets the executor will turn into final success, for example which arm pose or cube placement to aim for, or when an extra node pays for itself. Play cannot tell this either, because every demonstrated transition succeeded. So the choice is learned from the executor's own trials.

- **Success value.** Q(z, n, g, b) is the probability that the goal is reached within the remaining budget b when the executor is sent from z toward n next (n = g means the goal alone), and the same policy decides afterwards. Its inputs are the three latents, the budget, and the graph's estimates: hops from z and from n to the goal, and the edge probability from z to n. It is an ensemble of four bootstrapped members, and decisions take the minimum.
- **Trials.** The frozen executor acts at training resets, between the development and test seeds. Each decision is labelled with its episode's terminal success, so Q is a Monte Carlo evaluation of the acting policy. Round 0 follows the hop planner. Each later round follows the value fitted on all earlier trials, and the value is refitted after every round. At a share of decisions, the first choice is drawn in proportion to exp(-changes to the goal through the option). The trials are interactions with the simulator. Their count is reported as a cost.
- **Choice.** The options are the nodes that directly follow the current state in another region, plus the goal alone. The value ranks only proposals like those the trials tried: the hop planner's choice, the goal alone, and eight draws from the exploration distribution. The hop planner extends the chain from the chosen node, and each later node is chosen again by value when it is reached. Ranking every option instead selects the value's largest errors. In the first Cube Double pilot, the round-0 fit predicted 0.75 success for the options it picked from all successors, and 0.14 succeeded.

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
