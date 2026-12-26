# Reference networks and training recipes

> This document describes earlier option and route models. For the current route interface and planned measurement, see the [architecture](architecture.md). The key-chain baseline (archived) uses a separate completion and value.

These experiments used the `transformer` backbone on tokenized observations (Scene, BabyAI, Craftax-Classic). The `mlp` backbone (flat observations, every module an MLP) keeps the same stages and interfaces and stays as an internal baseline. Sizes are the Scene settings unless stated otherwise. [Architecture of the code](architecture.md) · [Experiments](experiments.md)

## The method

What to reach is decided in an abstract latent; how to reach it is generated in the real state space. [Method](latent-subgoal-research.md#the-method)

```
 history h, current state s_t, terminal goal g, budget b
        │
 (1) abstract encoder E_a ── JEPA + outcome supervision + invariance between states the success
        │                    test cannot tell apart (within and across episodes); a point = a region
        ▼
 (2) subgoal chain ───────── masked completion in E_a proposes regions z_1, z_2, … from (h, g, b);
        │                    the value picks the chain that maximizes final success (goal always a
        │                    candidate; direct pursuit is the lower bound)
        ▼ next region z_1
 (3) realization ─────────── generative model in the real state space: trajectory s_t → s* with
        │                    E_a(s*) in region z_1, conditioned on h and z_1; regenerated every few steps
        ▼ s_{t+1}, s_{t+2}, …
 (4) state-space executor ── follows the trajectory (inverse dynamics, tracker or near-goal policy;
        │                    task-dependent)
        ▼ actions
 (5) revise and replan ───── outcomes correct the value online; switch subgoals on a value drop,
                             expired duration or surprise; arrival judged by E_a's outcome head
```

| Part | Status |
|---|---|
| (1) Abstract encoder | Implemented: `--abstract` (within-episode invariance), `--abstract-across-draws` (across episodes) |
| (2) Subgoal chain | Implemented as the option planner below, on the abstract world model's proposals |
| (3) Realization | `--realize`: a keyframe flow in the state space and a tracker (`models/realization.py`, `planning/realization.py`, `evaluation/realization.py`) |
| (4) State-space executor | With `--realize`: a tracker toward the next keyframe, regenerated every 16 steps; the goal is still pursued by the latent-goal executor |
| (5) Revise and replan | Implemented: online correction (posterior, policy iteration, goal head, restored trials at training time), switching among cached candidates, `--arrival` |

The rest of this page describes the code. The single-module planner (sections Figure to Planning loop) is the base. [Two modules](#two-modules) adds the abstract world model and two substitutes for parts 3 and 4 that did not work and are kept as ablations. [Realization](#realization) gives parts 3 and 4 as they run in the method.

## Two modules

With `--abstract`, the latent of subgoals and the latent the executor acts on are separate. One encoder cannot serve both: trained with outcome supervision, it first encodes what the success test checks and then, as training goes on, lets the arm back into the latent without improving outcome prediction (in Scene, the distance between states the test cannot tell apart, relative to states it can, rose from 0.07 at 2,000 updates to 0.44 at 20,000).

| Module | Trained | Serves |
|---|---|---|
| Abstract world model `E_a`, `P_a`, `F_a` | `E_a` as `E` (JEPA, VICReg, outcome supervision on 2M pairs), plus invariance: the squared distance between `E_a` of two states that the success test cannot tell apart, weight 10. Pairs come from 2M draws within episodes and, with `--abstract-across-draws` (default 20M), from draws of any two archive states, kept up to the within-episode count. Then `P_a` and `F_a` on its frozen latents. | The value's inputs `z_t`, `z_g`; candidate subgoals sampled by `F_a`; the snapping bank; the outcome head `f(b)` judges arrival (`--arrival`). |
| Path model `P_p`, `F_p` (ablation) | On the frozen full encoder `E`, with the goal read through `E_a`: the same windows, so `P_p` and `F_p` learn the full-latent path from the history to a goal given as an abstract latent within a span. | Full-latent waypoints toward a chosen subgoal. The executor does not approach them (section 12 of the research plan). |
| Full encoder `E` and executor `π` | Kept from the one-module run. | `π` pursues full latents: the waypoints, or `E(s_goal)` for the goal. |

When the planner selects a sampled subgoal `(z_a, k)`, at a decision or by a switch, `F_p` samples one path from the current history toward `z_a` with span `k`: full latents at the offsets `⌊i·k/9⌋`, `i = 1 … 8`. The executor pursues each waypoint until the next one is due, and the last until `k` runs out. The goal option is pursued by `E(s_goal)` as before, so direct latent pursuit, the planner's floor, is unchanged. Restored trials follow paths the same way.

**Region executor (ablation).** `--region-executor` replaces the path model and `π` with a latent-goal GCIVL whose goals are `E_a` encodings of archive states, rewarded by the task's success test (`--region-executor-updates`, default 1M; `--region-executor-from` reuses one trained on the same abstract world model). Every option, the goal included, is then pursued by its abstract latent. It reached proposed regions twice as often as a full-latent executor, but once `E_a` ignores the cube's orientation it no longer places the cube (Scene Task 4: 0.93 to 0.03): a region drops the cues a placement is learned from.

**Arrival.** `--arrival p` ends a sampled subgoal when the outcome head of `E_a` gives probability at least `p` that the current state has reached it (budget 1); on held-out Scene pairs, `p = 0.9` has precision 0.90 and recall 0.89.

## Realization

With `--realize` (Scene), parts 3 and 4 of the method run in the real state space. This is the configuration frozen for the test split; the path model and the region executor above are not trained.

| Model | Design | Trained on |
|---|---|---|
| Realization flow | A DiT with one token per keyframe (width 256, depth 4, 4 heads). It generates the displacements of 16 keyframes from the current state, at offsets `round(i·k/16)`, conditioned on the current state, the abstract region `z` and the span `k` (16 to 256 steps). Sampling uses 16 flow steps. | Every archive segment `s_t … s_{t+k}`, with `E_a(s_{t+k})` as its region, so no labels are needed. 100,000 updates, batch 256. |
| Tracker | An MLP `π(a \| s, s', j)` (3 layers of 512 units) gives the action that moves `s` toward the state `s'` recorded `j ≤ 16` steps later. | Regression on archive actions. 100,000 updates, batch 1024. |
| Follower | When the planner chooses a subgoal `(z, k)`, the flow samples keyframes. The tracker moves toward the next keyframe not yet due, and the keyframes are generated again every 16 steps from the current state with the steps left. | — |

The terminal goal is still pursued by the latent-goal executor from its full encoding, so direct pursuit stays the planner's floor. With `--arrival p`, a subgoal ends early when the abstract outcome head judges its region reached with probability `p` or more. In Scene this changed little on development starts, so the frozen configuration ends subgoals on their duration.

The frozen Scene configuration is `--abstract --realize --goal-head --continuation policy --trial-share 0.2 --value-slots 4`, with three online rounds of 256 episodes on Tasks 2 to 5. [Commands](experiments.md#evaluate-the-method-on-the-scene-test-split)

## Route executor

The best result so far (test split, 8 seeds: 92.0 ± 2.0, offline data only) keeps the offline single-step planner (`offline/fast_floor`) and changes only how a chosen subgoal is executed: arm `offline/fast_floor_route`, with `--realize-route` naming a model trained by `wr scene-route-executor`. Its decisions and random streams are those of `offline/fast_floor`, so the two arms are a paired comparison.

| Model | Design | Trained on |
|---|---|---|
| Route executor | A flow with the realization's DiT blocks (width 256, depth 4, 4 heads): 16 keyframe tokens and 8 route-point tokens. It generates the next 128 actions as 16 keyframes 8 actions apart, conditioned on the current state and the chosen subgoal's whole route: the earlier points of the route it was sampled on and the subgoal last, in order, each with its place in the order, not a time. Points already passed stay in; where on the route the state is, and the pace, are the network's to infer. Sampling uses 16 flow steps. | Demonstration segments of 16 to 750 actions with 1 to 8 points evenly spaced on them, the last at the segment's end, and the current state anywhere on the segment. Weighted by contribution (below). 100,000 updates, batch 256. |
| `Same` | An MLP (2 layers of 256 units) on two abstract latents: does state `s` still pass the task's success test with anchor `a` as its goal. | Pairs 1 to 250 actions apart in one demonstration (nine in ten) or from anywhere, labeled by the task's success test from the task adapter. 4,000 updates. |
| Key changes | Along a demonstration, a cut where the state stops being the same as its anchor (`Same` below 0.5); cut durations are fitted as two kinds, passing and resting, and a key change is where a resting state begins. | — |
| Contribution | The fall of the actions needed to reach the segment's end, per action, up to the next key change. Actions needed come from the latent-goal GCIVL value: a value `v` with discount `γ` means `log(1 + (1 − γ)v) / log γ` actions. Twice the batch is drawn and sorted by the actions left to the end; of each two neighbours the one contributing more is kept. | — |
| Follower | The tracker of the realization moves toward the next keyframe due; keyframes are generated again every 16 actions. | — |

Demonstrations and the success test reach these models through the task adapter (`adapters/`), so they are written once for every task.

## Notation

| Symbol | Meaning |
|---|---|
| `s_t`, `a_t` | Observation and action at step `t` (Scene: 40 features, 5 continuous actions; BabyAI and Craftax: discrete actions) |
| `h` | History: the last 4 observations and their incoming actions |
| `g` | Terminal goal observation |
| `b` | Remaining action budget |
| `z = E(s)` | Latent state: `S` slots of `d` (Scene 4 × 8 = 32; BabyAI 4 × 16 = 64), flattened wherever it is stored, scored or pursued |
| `k_1 … k_8` | Query offsets, `k_i = ⌊i·b / 9⌋` |
| `λ` | Time cost per action (planner: 0.001) |
| `π_g` | Direct pursuit: the executor pursuing `z_g` for the whole remaining budget |

## Figure

```
 s ─► tokenizer ─► tokens [N, F] + types + mask      (parameter-free; Scene 6 tokens, BabyAI ≤ 50, Craftax 80)
                     │
 ┌───────────────────▼──── (1) Encoder E: JEPA + outcome supervision ─────────────────────────────┐
 │ Transformer (2 layers, width 128) ─► slot attention (4 queries) ─► z = 4 × 8                     │──► z_t, z_g
 │ losses: predict E_ema(s_{t+k_i}) from context with 25% of tokens dropped · VICReg ·              │
 │         logit P(reach g within b) = f(b) − ‖E(s) − E(g)‖ on archive segments                     │
 └──────────────────────────────────────────────────────────────────────────────────────────────────┘
                     │ frozen
 ┌───────────────────▼──── (2) Predictor P: causal Transformer (3 layers) ─────────────────────────┐
 │ [z_g, b, (z_h, a_h) × 4, query(k_1 … k_8)]                                                      │──► ẑ_{k_1…k_8} (mean forecast)
 └──────────────────────────────────────────────────────────────────────────────────────────────────┘
                     │ frozen
 ┌───────────────────▼──── (3) Residual flow F: DiT (3 layers), 12 Euler steps ───────────────────┐
 │ one token per offset (noisy residual, ẑ_k, k); adaLN-Zero on flow time + context                │──► z^(j)_{k_i} = ẑ_{k_i} + σ ⊙ r^(j)
 └──────────────────────────────────────────────────────────────────────────────────────────────────┘
                     │  8 samples × 8 offsets × 3 proposal budgets {b, b/2, b/4} = 192, + z_g = 193 candidates
 ┌───────────────────▼──── (4) Values (4 bootstrap heads each; slot pooling, then MLP 512 × 3) ────┐
 │ Q(z_t, z_g, z, k, b, λ)   sampled options: semi-Markov backups                                  │
 │ V_prior(z_t, z_g, b, λ)   offline upper expectile (0.7) of Q, frozen online                      │──► argmax over 193
 │ V_post(z_t, z_g, b, λ)    online mean of Q over the planner's value choices                      │     (z*, k*)
 │ G(z_t, z_g, b, λ)         the goal option: outcomes of goal pursuit only (--goal-head)           │
 │ V(z_t, z_g, b, λ)         policy iteration: greedy planner's returns (replaces V_prior, V_post)  │
 └──────────────────────────────────────────────────────────────────────────────────────────────────┘
                     │ (z*, k*)
 ┌───────────────────▼──── (5) Executor π: latent-goal GCIVL ─────────────────────────────────────┐
 │ π(a | s_t, z*): MLP 512 × 3 on the flat observation and the slot-pooled goal                    │──► a_t (for at most k* actions)
 │ V_π(s_t, z*): two value heads; acts with the mean action (Scene) or the most likely action      │
 └──────────────────────────────────────────────────────────────────────────────────────────────────┘
                     │ environment step
                     └──► every step: re-score, switch among cached candidates, or sample again
```

## Modules

1. **Encoder `E` (JEPA with outcome supervision).** A tokenizer turns the flat public observation into typed tokens; a 2-layer Transformer and slot attention give `S` slots of `d`. Losses:
   - **Prediction (JEPA):** the online encoder sees the context with 25% of tokens dropped; a predictor head predicts the target encoder's latents `E_ema(s_{t+k_i})` of full future observations. `E_ema` is an exponential moving average of `E`.
   - **VICReg:** keeps the latent from collapsing.
   - **Outcome supervision (weight 10):** `logit P(reach g within b) = f(b) − ‖E(s) − E(g)‖`, labeled by the task's own success test on archive segments, so latent distance follows what decides success.

   A decoder fitted afterwards on the frozen `E` serves diagnostics only.
2. **Predictor `P`.** A causal Transformer over the goal latent, the budget, the encoded history with its actions, and one query token per offset. It outputs the mean latent at each of the 8 offsets: a deterministic forecast.
3. **Residual flow `F`.** A DiT with one token per offset learns, by conditional flow matching, the residual between the true future latents and the forecast, scaled per dimension by `σ`. Each sample is one possible future across all 8 offsets.
4. **Values.** An option is "pursue latent `z` for at most `k` actions". Reward: terminal success (1) minus `λ` per action; returns are undiscounted and every bootstrap is clipped to `[−λ(b − k), 1 − λ]`. Each function has 4 heads, each trained on a bootstrap mask (0.8) of every batch; the heads' spread is the planner's switching margin.
   - **`Q`** scores sampled options. Target: `1 − λd` if the goal is reached after `d` actions during the option, `−λb` if the budget runs out, otherwise `−λk + C(s_{t+k})`, where the continuation `C` is chosen by `--continuation`: `max(V, G)` (default), `V`, `G`, or `policy`, the planner's own `V` below.
   - **`V_prior`** (offline): the upper expectile (0.7) of the target `Q` over the options the archive pursued from a state. It assumes the executor repeats the demonstrator's options, so online it is frozen as a prior.
   - **`V_post`** (online, `--posterior`): initialized from the prior, then the mean of the target `Q` over the options the planner chose by value from a state. Every backup bootstraps from it.
   - **`G`** (`--goal-head`): the return of pursuing `z_g` uninterrupted for the rest of the budget. Targets are outcomes, never bootstraps: archive goal options followed to their end offline; online, goal trials only. The planner ranks the goal candidate by `G` instead of `Q`.
   - **`V` under policy iteration** (`--continuation policy`, with `--goal-head`; replaces `V_prior` and `V_post`): the value of one planner, fitted only on Monte Carlo returns of that planner's own episodes, never on a maximum over options. Generation 0 is direct pursuit, so offline `V` fits the same goal outcomes as `G`. Each online round, the planner that ranks options by the current `Q` (with `floor`) plays one greedy episode per training reset; `V` is refitted on returns at every 8th state of those episodes (latest round only), and `Q = −λk + V(landing)` then values "pursue `z`, then continue as that planner". The next round's planner improves on it in turn, so chains of subgoals grow one generation at a time.
5. **Executor `π` (latent-goal GCIVL).** Goal-conditioned implicit V-learning (expectile 0.9, discount 0.99) on raw observations with frozen latent goals `E(s_goal)`, standardized before the networks (`normalize_goals`). Value goals mix the current state (0.2), a later state of the same trajectory (0.5) and a random state (0.3). A goal counts as reached when the task's success test holds between the state and the goal's observation (`success = "task"`). The actor learns by advantage-weighted regression (`α = 10`; weighted cross-entropy for discrete actions) and acts deterministically: the mean action, or the most likely one. It pursues any latent, sampled or `z_g`. It is not updated online.

## Training order

Each stage is trained on the frozen outputs of the stages before it.

| Stage | Trains | Data |
|---|---|---|
| 1 | `E` (with `E_ema`, the prediction head and `f(b)`) | archive windows, outcome-labeled segments |
| 2 | `P` | archive windows, frozen `E` |
| 3 | `F` | residuals of `P`, frozen `E` |
| 4 | `π` | archive, goals = frozen `E` of archive states |
| 5 | `Q`, `V_prior` (and `G` offline) | 1M hindsight options from the archive: segment `s_t → s_{t+k}` pursued `E(s_{t+k})`; 25% pursue the terminal goal; 20% of goals come from another trajectory |
| 6 | `Q`, `V_post` (or `V`), `G` | 3 rounds of 256 training-reset episodes, mixed 1:1 with stage 5 options, 50k updates per round |

Stage 6, online correction, collects with the planner itself:

- At each decision a random sampled candidate is pursued instead of the value's choice with probability 0.2; these attempts train `Q` but not `V_post`.
- Every training reset also gets one episode of uninterrupted goal pursuit, a goal trial.
- Under policy iteration, the collecting planner keeps the goal as its default (`floor`), and every training reset also gets one episode of the same planner without exploration, whose returns fit `V`. Offline `V` fits the demonstrator's goal outcomes; with `--direct-first`, round 0 fits `V` on the executor's goal trials instead, so generation 0 is the executor's own direct pursuit.
- With `--trial-share 0.2`, the simulator is restored, during training only, at 20% of the collecting planner's decisions: from there the executor pursues the goal, and where the value chose a subgoal, holds it for its duration and then pursues the goal. With `--trial-candidates n`, up to `n` sampled candidates are held for their duration from each restored state: the chosen subgoal, then the highest-ranked others valued above `G`, each an attempt with its real landing, so the candidates a maximum would pick learn where the executor actually ends up. Every 8th state of a goal pursuit is a goal-trial label for `G`. Trial steps are counted apart (`trial_environment_steps`). Evaluation never restores.
- `--reuse-executor` (tokenized tasks) and `--regions` (Scene) keep stages 1 to 4 from an earlier run, so only the values change.

## Planning loop

1. **Decide.** `P` and `F` propose candidates under budgets `b`, `b/2` and `b/4` (`fast`; the `options` arms use `b` only). A sample at offset `k_i` is the option "pursue it for at most `k_i` actions". The goal `z_g`, pursued for all of `b`, is added: 193 options. `Q` (mean over heads) scores every sampled option under the true remaining `b`, `G` scores the goal, and the planner pursues the argmax.
2. **Every step,** `Q` re-scores the current option with its remaining duration together with the cached candidates (the goal by `G`):
   - **switch** to a cached candidate that beats the current one by more than the larger of their head spreads;
   - **decide again** (step 1) when the current option's value falls by more than its spread at selection (`value`), or its duration runs out (`duration`), or the encoded observation leaves the predicted latent path (`surprise`, off by default).
3. The executor acts toward the current option's latent.

The terminal goal is one candidate in every comparison. Direct latent pursuit (`direct_latent`) is this loop with the goal as the only candidate. Its re-scoring then never changes the choice, so it pursues `z_g` for the whole budget.

Two settings change this loop (the `fast_floor`, `fast_snap` and `fast_snap_floor` arms; `offline/fast_floor` plays the offline value with the floor):

- **`floor`:** the goal is the default. The planner leaves it, at a decision or by a switch, only if the candidate's advantage over `G`, valued by heads that took no part in choosing it, exceeds its spread across heads.
- **`snap`:** every sampled latent is replaced by the nearest of 200,000 encoded archive states, so candidates lie on the encoding manifold.

## Component count

At a decision, the choice passes through `E`, `P`, `F`, `Q` or `G`, and `π`; its training targets pass through `V_post`, which bootstraps from `Q`, and in stage 5 through `V_prior`. Of these, `G` and the executor's success labels are fitted on outcomes only. `Q`, `V_prior` and `V_post` bootstrap from one another. Under policy iteration `V` is also fitted on outcomes only, so `Q` bootstraps from one outcome-fitted value and nothing bootstraps from `Q`.

## MLP backbone

`backbone = "mlp"` replaces the tokenizer, Transformer encoder and slot pooling with a one-hidden-layer MLP (40 → 512 → 32), the causal predictor with a 3-layer MLP, and the DiT with an MLP velocity field. The MLP predictor also reads the first two observation features of the current state and of the goal (a Maze2D position). Maze2D and the earlier Scene runs use it. `representation = "reconstruction"` trains `E` as an autoencoder instead, the earlier baseline.

| Tokenizer | Tokens per observation |
|---|---|
| Scene (40 features) | arm proprioception, cube, 2 buttons, drawer, window: 6 |
| BabyAI (7×7×3 view + heading) | one per visible cell (object, color, state, position), heading: up to 50 |
| Craftax-Classic symbolic (1345) | 63 terrain cells (blocks, mobs, position), 12 items, 4 vitals, 1 status: 80 |

Tokenizers are parameter-free functions of the flat public vector, so archives, windows and attempt records keep flat observations, and discrete actions are stored one-hot.
