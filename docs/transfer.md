# Reusing changes across play trajectories

Can a planner assemble a useful instruction when examples of its parts occur in different demonstrations? This development experiment reuses a [trajectory JEPA checkpoint](experiments.md#train-and-evaluate-trajectory-jepa), the frozen token encoder and the same conditional flow executor and tracker. It fits no additional weights. It tests one explicit rule for combining changes. A learned model of when a change applies remains an open question.

## Procedure

1. Index forward pairs of settled observations from the training archive, including episode boundaries as possible endpoints. Both observations must belong to the same episode and be within one task budget. No action sequence is replayed.
2. Use the encoder's public tokenizer and learned embeddings. For each aligned token, substitute it into four fixed training backgrounds. Pool each mixed state with the frozen encoder. Concatenate the four readouts as a key. All tokens, including the robot, compete under the same rule. This requires a fixed token layout with consistent identities across episodes.
3. Assign each segment to the token with the largest squared key displacement. For that token, rank examples by the sum of the squared key errors at the start and end plus the total squared displacement of other tokens in that example. Retrieve up to 64 per token. This cost only orders examples.
4. Use the last prefix anchor or current observation as the left boundary, and the first suffix anchor or goal as the right. Sample token orders without replacement, favoring larger boundary changes. Vary the number of changes and the donor rank. Each new change in a route uses a different training episode. Replace the chosen token with its donor endpoint, retain earlier edits and re-encode the entire state as one latent instruction. Record the token, training episode and two archive rows for each edit.
5. Score the whole ordered route including any fixed prefix and suffix with the same critic conditioned on history, present state, goal and remaining budget. The empty gap is always an option. Evaluate terminal success by executing the selected instruction under the original time limit.

The default `predictive` keys use the dimensions targeted by masked future prediction. `reach` uses the separately pooled dimensions trained on terminal outcomes and requires a checkpoint with reach slots. Both use the **same full code** for instructions and scoring. The encoder training, the tokenizer and the source of settled points can all contribute prior information. Comparing readouts cannot isolate the effect of training on JEPA alone.

## Running the comparison

Use a fresh output directory per environment and readout. Set `--trained` to a fitted trajectory run whose source archive, key changes, executor and tracker remain available. The default dataset root is `results/datasets/ogbench`.

```bash
uv run --no-sync wr transfer-eval --env cube-double \
  --trained results/sparse-pilot/cube-double-full --readout predictive \
  --out results/transfer-example/cube-double --eval-offset 180 \
  --eval-repeats 3 --trials 2 --eval-workers 4
```

Repeat with `--env scene` and its corresponding paths. Each task gets three development resets here and two paired controller noise streams per reset. The CLI plans once at reset with an empty history and full budget. For a gap inside a partly specified plan, call [ChangeBank.propose](../src/worth_reaching/planning/transfer.py) with public observations for the anchors, pre-action observation/action history and a remaining fraction in (0, 1]. Retrieval uses the two gap boundaries. The scorer and the completion model also see the wider context.

| Arm | Instruction |
| --- | --- |
| `goal_only` | Send only the encoded terminal goal to the same controller. |
| `completion` | Use one generated fill for every allowed length, including zero. |
| `copy` | Use each donor's entire end state. |
| `transfer` | Use the cumulative local edits from the same donors in the same order. |
| `hybrid` | Keep the edits and, where space permits, generate one additional point before or between them. |
| `copy_pair`, `transfer_pair` | Execute the first two-change example in each representation, before critic selection. Only available if two changes could be sampled. |

At reset each ranked arm normally scores eight candidates including the empty route. Retrieval can return fewer when no example applies. The candidate lengths and the number of distinct routes can differ. Hybrid uses extra inference calls to fill individual gaps. This comparison matches the execution budget and nominal selection count, with unequal proposal compute. Identical selected instructions within one start share executions.

The [runner](../src/worth_reaching/evaluation/transfer.py) saves a manifest with hashes and reference backgrounds, per-start `pool.json` with routes and scores frozen before any execution, `route-*.json` with outcomes and costs, and `summary.json` with paired differences. Candidate indices map into the deduplicated target list. Source lists follow candidate order for copy, transfer and hybrid. Bootstrap intervals resample whole starts within tasks and weight tasks equally. They do not include variation across training seeds.

## Interpretation

A donor endpoint can describe an impossible combination in the new scene. Replacing a token also imports its incidental features. An edit carries an absolute endpoint, so relative operations and changes that must be undone can be missed. One edit per token rules out some multi-stage procedures. A retrieved segment, a plausible intermediate code and a useful executable instruction are three separate observations. Require paired terminal gains on fresh starts before changing the reference planner.
