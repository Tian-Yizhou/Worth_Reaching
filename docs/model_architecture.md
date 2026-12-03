# Model Architecture

A text version of the method figure. Two backbones share the same stages, interfaces and planning loop: `mlp` (flat observations, every module an MLP; the earlier runs) and `transformer` (tokenized observations, [below](#transformer-backbone)). Sizes are the Scene settings: latent size 32, width 512, a history of 4 steps, 8 query offsets, 4 value heads. [Architecture of the code](architecture.md) · [Experiments](experiments.md)

## Notation

| Symbol | Meaning |
|---|---|
| `s_t`, `a_t` | Observation and action at step `t` (Scene: 40 features, 5 actions) |
| `h` | History: the last 4 observations and their incoming actions |
| `g` | Terminal goal observation |
| `b` | Remaining action budget |
| `z = E(s)` | Latent state from the encoder `E`, 32 dimensions |
| `k_1 … k_8` | Query offsets, `k_i = ⌊i·b / 9⌋` |
| `λ` | Time cost per action |

## Figure

```
                 ┌──────────────────────────── (1) Encoder E (JEPA + outcome) ───────────────────────────┐
 s_t ───────────►│ E: MLP 40 → 512 → 32                                                                  │──► z_t
 g   ───────────►│ trained by: latent prediction of E_ema(s_{t+k_i}) · variance-covariance · P(reach g | b)│──► z_g
                 └────────────────────────────────────────────────────────────────────────────────────────┘
                                │ frozen
                                ▼
                 ┌──────────── (2) Predictor P (JEPA predictor, deterministic forecast) ───────────┐
 E(h), actions, ─►│ MLP, 3 layers → 8 × 32                                                          │──► ẑ_{k_1…k_8}
 z_g, b, k_i      └─────────────────────────────────────────────────────────────────────────────────┘     (mean future)
                                │ frozen
                                ▼
                 ┌──────────── (3) Residual flow F (conditional flow matching) ───────────────────┐
 noise ─────────►│ MLP velocity field, 12 Euler steps, conditioned on the context and ẑ            │──► z^(j)_{k_i} = ẑ_{k_i} + σ ⊙ r^(j)
                 └─────────────────────────────────────────────────────────────────────────────────┘     8 samples × 8 offsets
                                                                                                         × 3 budgets {b, b/2, b/4}
                                                                                                         + z_g  →  193 candidates
                                │
                                ▼
                 ┌──────────── (4) Option value Q, V (budget-conditioned, SMDP) ──────────────────┐
 z_t, z_g, z, k, ►│ Q(z_t, z_g, z, k, b, λ): 4 MLP heads                                           │──► choose (z*, k*)
 b, λ            │ V(z_t, z_g, b, λ): offline prior (upper expectile) · online posterior           │     maximizing Q
                 └─────────────────────────────────────────────────────────────────────────────────┘
                                │ (z*, k*)
                                ▼
                 ┌──────────── (5) Executor π (latent-goal GCIVL) ────────────────────────────────┐
 s_t, z* ───────►│ π(a | s_t, z*): actor MLP; V_π(s_t, z*): two value heads                        │──► a_t   (for up to k* steps)
                 └─────────────────────────────────────────────────────────────────────────────────┘
                                │ environment step
                                └──► re-score every step: switch, sample again, or continue
```

## Modules

1. **Encoder `E` (the embedding; JEPA-style).** A one-hidden-layer MLP maps a normalized observation to a 32-dimensional latent. Training uses three losses:
   - **Prediction (JEPA):** a predictor head predicts the latents of masked future states `E_ema(s_{t+k_i})` from the encoded context. The target encoder `E_ema` is an exponential moving average of `E`.
   - **Variance-covariance regularizer (VICReg):** keeps the latent from collapsing.
   - **Outcome supervision:** `logit P(reach g within b) = f(b) − ‖E(s) − E(g)‖`, labeled by the task's own success test on archive segments.

   Latent distance therefore tracks how hard a goal is to reach, and states that the success test cannot tell apart are close together. A decoder is fitted afterwards on the frozen `E`, for diagnostics only; planning never decodes. `representation = "reconstruction"` instead trains `E` as an autoencoder, which was the earlier baseline.
2. **Predictor `P` (the JEPA predictor).** Inputs:
   - the encoded history, its actions and a validity mask;
   - `z_g`;
   - the first two observation features of the current state and of the goal;
   - `b`;
   - the offsets.

   Output: the mean latent at each of the 8 offsets, a deterministic forecast of where the trajectory will be.
3. **Residual flow `F` (the generative model).** Conditional flow matching on the residual between the true future latents and the forecast, scaled per dimension by `σ`, with the same inputs as `P` plus the forecast. Sampling integrates the velocity field from noise in 12 Euler steps and adds the residual to the forecast. Each sample is one possible future across all 8 offsets. Samples are candidates for intermediate goals, not commands.
4. **Option value `Q`, `V` (the selector).** An option is "pursue latent `z` for at most `k` actions".
   - `Q` scores options; `V` scores states.
   - Reward: terminal success minus `λ` per action.
   - Learned by semi-Markov backups, clipped to the returns still possible.
   - **Offline:** on hindsight options from the archive. `V` is an upper expectile, a prior from the demonstrator.
   - **Online:** on the executor's own attempts. A separate posterior `V`, fitted on the planner's value-chosen attempts, bootstraps every backup.
   - **Goal head `G` (`--goal-head`):** `G(z_t, z_g, b, λ)` values pursuing the goal uninterrupted for the rest of the budget and ranks the goal candidate in place of `Q`. Its targets are outcomes only: archive goal options shown to their outcome offline; goal trials online, from uninterrupted goal pursuit and from states restored during training (`--trial-share`). A subgoal's backup continues with `max(V, G)` at its landing, so a subgoal that makes the goal reachable gains the goal's value (`--continuation` selects `V` or `G` alone instead).
   - Four heads give a spread across estimates.
5. **Executor `π` (latent-goal GCIVL).** Goal-conditioned implicit V-learning on raw observations, with frozen latent goals `E(s_goal)`. Value goals mix the current state, a later state of the same trajectory and a random state; the actor learns by advantage-weighted regression. A goal counts as reached when the task's success test holds between the state and the goal's observation (`success = "task"`). Goals are standardized before the networks (`normalize_goals`). It pursues any latent, sampled or `z_g`.

## Training order

Each stage is trained on the frozen outputs of the stages before it:

| Stage | Trains | Data |
|---|---|---|
| 1 | `E` (with `E_ema`, the prediction head and `f(b)`) | archive windows + outcome-labeled segments |
| 2 | `P` | archive windows, frozen `E` |
| 3 | `F` | residuals of `P`, frozen `E` |
| 4 | `π` | archive, goals = frozen `E` of archive states |
| 5 | `Q`, prior `V` | hindsight options from the archive |
| 6 | `Q`, posterior `V`, `G` | executor attempts on training resets, mixed with stage 5 options; `G` on goal trials only |

## Planning loop

1. At a decision, `P` and `F` propose candidates under budgets `b`, `b/2` and `b/4`. A sample at offset `k_i` is the option "pursue it for at most `k_i` actions". The goal `z_g`, pursued for all of `b`, is added: 193 options in all.
2. `Q` scores every option under the true remaining `b`. The best `(z*, k*)` is pursued by `π`.
3. Every step, `Q` re-scores the current option against the cached candidates and switches when another is clearly better. The planner samples again when `k*` runs out, the value drops, or `E(s_t)` leaves the predicted latent path.

The terminal goal competes in every comparison, so intermediate goals are used only when `Q` rates them above going straight to `g`.

## Transformer backbone

`backbone = "transformer"` (`models/transformer.py`) keeps every interface: a latent is `S` slots of `d` (Scene: 4 × 8), flattened to one vector of size `S·d` wherever it is stored, scored or pursued.

```
 s (flat public vector) ─► tokenizer ─► tokens [N, F] + types + mask
                                         │ per-type linear + type/index embeddings
                                         ▼
 (1) E: Transformer encoder (2 layers, width 128) ─► slot attention (S queries) ─► z = S × d
       JEPA: online E sees context tokens with 25% dropped; E_ema sees full future observations
 (2) P: causal Transformer over [z_g, b, (z_h, a_h) × 4, query(k_1 … k_8)] ─► ẑ_{k_1…k_8}
 (3) F: DiT, one token per offset (noisy residual, ẑ_k, k), adaLN-Zero on flow time + context
 (4) Q, V: per head, attention pooling of each latent's slots ─► MLP (as above)
 (5) π: attention pooling of the goal's slots ─► MLP on observation and goal; categorical
        actor (weighted cross-entropy) for discrete actions
```

| Tokenizer | Tokens per observation |
|---|---|
| Scene (40 features) | arm proprioception, cube, 2 buttons, drawer, window: 6 |
| BabyAI (7×7×3 view + heading) | one per visible cell (object, color, state, position), heading: up to 50 |
| Craftax-Classic symbolic (1345) | 63 terrain cells (blocks, mobs, position), 12 items, 4 vitals, 1 status: 80 |

Tokenizers are parameter-free functions of the flat public vector, so archives, windows and attempt records keep flat observations and discrete actions are stored one-hot. The Transformer predictor reads only latents, actions, the budget and the offsets; the MLP predictor's two raw observation features (`observations[:, -1, :2]`, a Maze2D position) are not used.
