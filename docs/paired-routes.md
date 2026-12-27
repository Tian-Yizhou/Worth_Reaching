# Learning from alternative instructions at the same decision

## Objective

Let x contain public history, current latent state, terminal goal and remaining budget. A route r is a variable-length sequence of intermediate latent states. Append the goal to every instruction. For a frozen executor E and continuation rule, define

    V_E(x,r) = E[1{goal hit before or at the deadline} | x, send r to E]
    gain(x, L, U, R) = V_E(x,L + U + R) − V_E(x,L + R)

Here L and R are ordered anchors around the gap. The same change can help one continuation and hurt another. A single network reads the entire instruction. Compare two replacements by subtracting their complete scores. Compare a detour to the empty route separately. Choose the highest score with direct pursuit first on exact ties. The deadline already charges for time. A detour need not move closer to the goal.

The [play model](architecture.md#trajectory-completion) learns a proposal distribution over unobserved spans. A trajectory in play reveals one realized future. Conditioning on that future and assigning it a score has a different interpretation from asking the controller to execute an instruction. The latter is the estimand here. Extra interaction is explicit and optional. No evidence from development starts enters either fit.

## One learning cycle

1. Fit the existing JEPA generator and observational critic offline. Keep the predictive encoder, proposal parameters, conditional flow and tracker frozen through the comparison. The named play prior below uses imitation without score guidance.
2. On alternating training resets, decide at the start or after a uniformly sampled number of goal-only controller steps from 1 through half the limit. Count premature terminations and all replay costs. Retain up to four uniformly spaced pre-action observations and actions, the current state, remaining fraction and goal.
3. Draw a play proposal of length 2 through 7 uniformly. Sample the left boundary of a nonempty span and then its end, leaving at least one unchanged suffix point. Make a same-length replacement by conditional masked generation. Execute direct, full, span omitted and span replaced. Use the same reset, prefix actions, remaining budget and controller stream within a group. Verify the public observations along the replay. Use only the actual terminal hits, including failed attempts. No simulator snapshots or hand-labeled landmarks.
4. For each arm i write e_i = V(x,r_i) − y_i. Fit the existing Transformer critic with the mean of two errors, the mean squared e_i and the mean squared (e_i − e_j) over unordered pairs within a group. The latter equals twice the sample variance of e. This reweights within-context errors and introduces no new labels. The absolute term anchors the common score level. Compare with absolute error alone from identical initial weights, groups, batches and optimizer steps. Both objectives have the same population target with sufficient capacity. Any advantage from pairing must be demonstrated empirically.
5. Freeze both checkpoints. At a development reset share one draw per length 0–7 and the two edited routes. Score all ten with each critic. Also record the original eight-candidate selection. Freeze all decisions before executing the chosen instructions. Across compared arms reuse identical instructions and controller noise. The first high-level route is fixed. The state-space controller still regenerates keyframes during execution.

This cycle optimizes selection over the support of a fixed play proposal. The generated span can revisit earlier states and is conditioned on the ordered suffix. The algorithm does not guarantee a minimal plan or coverage of unseen combinations. Distribution shift between generated routes and actual play, and between training histories and initial decisions, remains possible.

## Reproduction

Use source directories with a trained abstract encoder, route executor and realizer. Use fresh output paths. For Cube Double replace `scene` with `cube-double`.

```bash
uv run --no-sync wr trajectory-jepa --env scene --source results/reach-abstract/scene-7 \
  --out results/paired-example/scene-prior --imitation-only --seed 7 \
  --episodes 1000 --windows 32768 --updates 1000 --eval-repeats 0
uv run --no-sync wr paired-routes --env scene \
  --trained results/paired-example/scene-prior --out results/paired-example/scene \
  --train-offset 5000 --train-repeats 4 --updates 40 \
  --eval-offset 240 --eval-repeats 2 --trials 1 --eval-workers 10
```

For a held-out interaction task use repeated `--train-task` flags, e.g. 1 through 4, and score all five. This leaves the offline play distribution unchanged. For a matched system comparison use the same development offset and repeats on [scene-options](experiments.md) with the appropriate frozen reference weights. Offset selection is restricted to development.

The output includes `manifest.json`, training histories, gaps, instructions, outcomes and costs in `train/`, `training.json`, `absolute.pt`, `paired.pt`, frozen pools and trial logs in `dev/`, and per-task paired differences in `summary.json`. One episode corresponds to one actual attempt. All prefix replays count toward training environment steps. Intervals resample matched starts within each task. Small runs cannot resolve generality.

Load either checkpoint with `TrajectoryJEPA.load`. For unconstrained planning use `alternatives(model, history, current, goal, remaining, seed=seed).candidates` from [paired_routes.py](../src/worth_reaching/models/paired_routes.py), then `model.score` over the intermediate sequences. For mandatory user anchors, use `model.plan(..., prefix=L, suffix=R)` to preserve them. The gain is a model prediction. Measure it with independent executions before drawing a causal conclusion.

To evaluate the same two fitted critics on other development seeds, supply the same prior, a fresh output directory and `--reuse`. This path validates the original prior and controller hashes and performs zero training interactions.

```bash
uv run --no-sync wr paired-routes --env scene --trained results/paired-example/scene-prior \
  --reuse results/paired-example/scene --eval-offset 242 --eval-repeats 2 \
  --out results/paired-example/replay/scene --eval-workers 10
```

## Held-out decisions

Restrict execution fitting to Tasks 1–4. The normal run evaluates all tasks at reset and groups its results under `development.by_exposure`. Every requested training task counts as exposed even if its attempts end early. For a frozen replay, exposure is derived from the original training reset list. The prior and controller can still contain relevant offline play. This split tests generalization of the critic update across tasks.

```bash
uv run --no-sync wr paired-routes --env scene --trained results/paired-example/scene-prior \
  --train-task 1 --train-task 2 --train-task 3 --train-task 4 \
  --train-offset 5100 --train-repeats 4 --updates 40 --eval-offset 260 \
  --eval-repeats 4 --eval-workers 12 --out results/paired-example/restricted
uv run --no-sync wr paired-routes --env scene --trained results/paired-example/scene-prior \
  --reuse results/paired-example/restricted --held-out-gaps --eval-offset 270 \
  --eval-repeats 8 --eval-workers 8 --out results/paired-example/gaps
```

The second command uses only the tasks absent from the fitted run. It requires one trial per start. A dedicated random stream controls a goal-only prefix of 1 to half the action limit. After that prefix, the frozen prior proposes a plan. Select an internal span leaving at least one later instruction. Each critic ranks the original, omission and replacement with the same visible anchors. Direct pursuit drops those commitments and is reported separately. It cannot win the constrained decision. The fixed suffix is an instruction to the controller, with no guarantee it will actually visit each point.

For each eligible start, `dev/*.decision.json` contains public context, scores, targets and choices saved before any branch executes. The corresponding result contains all four terminal outcomes. Only surviving prefixes enter the conditional comparison. Earlier terminations and their steps are counted separately. An empty metrics dictionary means no prefix reached the decision. `informative` counts decisions with unequal outcomes among the three anchored alternatives. `uniform` averages their outcomes within a start. A single shared noise draw cannot identify the best route for a particular start.

Keep this comparison separate from initial planning. Both the context and available actions differ. To test recombination from play, separately remove whole episodes containing both target factors, check each factor still occurs in other episodes, and retrain all archive-dependent components. A task held out only from interaction fitting cannot establish that stronger result.

## Position relative to earlier work

[HIQL](https://arxiv.org/abs/2307.11949) learns hierarchical policies with latent states as high-level actions. [HDFlow](https://proceedings.mlr.press/v306/nandiraju26a.html) generates strategic subgoal sequences and realizes trajectories through flow. The claim to test here is narrower. Does supervision on executed edits of a whole instruction improve the selection of useful changes from play, given the same low-level policy and interaction budget? These comparisons alone establish no novelty claim.
