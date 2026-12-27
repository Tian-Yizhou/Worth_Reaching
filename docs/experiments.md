# Running reference experiments

These commands reproduce the existing baselines. See [paired route deletion](#paired-route-deletion) for the frozen intervention experiment. Use a fresh output directory for each run and keep previous evaluation splits frozen.

Use Python 3.12 or newer and run from the repository root. Install the project with the `ogbench` extra and a training extra. The code covers OGBench Scene and Cube Double; other tasks were removed on 2026-12-24 and remain in Git history. [Project setup](../README.md#setup)

## Choose a workflow

Each row lists the experiment extra to pass to `uv sync --locked`. For model training, also select `--extra training-cpu` or `--extra training`. Include all extras you want to keep in the same sync command. Run `uv run --no-sync wr --help` to list commands and `uv run --no-sync wr COMMAND --help` for their options.

| Workflow | Experiment extra | Inputs and next step |
| --- | --- | --- |
| [OGBench Scene](#run-state-based-ogbench-scene) | `ogbench` | Download the Scene play archive, qualify the GCIVL executor with `scene-executor`, then train `scene-regions`. |
| [Latent options in Scene](#plan-with-latent-options-in-scene) | `ogbench` | Reuse a `scene-regions` run's world model and latent executor, then fit the option value and compare the planner with direct execution. |
| [Two modules and routes](#plan-with-two-modules) | `ogbench` | The abstract world model, the realizer and the route executor (`scene-options --abstract --realize`, `scene-route-executor`). |
| [Chains of key changes](#plan-over-chains-of-key-changes) | `ogbench` | The reachability baseline uses `key-chain` on a route-executor run. |
| [Other manipulation tasks](#run-the-method-on-other-manipulation-tasks) | `ogbench` | Download the task's play archive and run the Scene stages with `--env`, e.g. `cube-double`. |

Checkpoint names depend on the stage. Keep each run directory with its manifest.

## Check a development installation

From the repository root, install the CPU dependencies used by CI and run the repository checks.

```bash
uv sync --locked --group dev --extra training-cpu --extra ogbench
uv run --no-sync ruff check .
uv run --no-sync ruff format --check src tests
uv run --no-sync pytest -o addopts=
```

The command above runs both tiers in one process, as in CI. Use `uv run --no-sync pytest` for fast checks and `uv run --no-sync pytest -m slow` for the two trajectory CLI checks alone. Each trains on a generated archive and replays a saved model on one paired OGBench reset. No dataset download is needed. Tests default to hidden GPUs and one OpenMP thread.

## Run artifacts

Artifacts stay in `results/` on the server. Git and the Mac sync scripts exclude the entire directory.

| Directory | Contents |
| --- | --- |
| `results/datasets/` | Complete trajectory collections and their logs |
| `results/scene-executor-dev.*/`, `results/token-dev.*/`, `results/reach-abstract/`, `results/key-chain*/` | The kept pipeline runs; `docs/status.md` lists which ones each stage reuses |
| `results/checkpoints/` | Policy and model weights |
| `results/external/` | Isolated benchmark source trees and environments |
| `results/_archive/` | Archived experiment runs, code snapshots and path maps |

Use a new output directory for each run. Keep long collection and training runs in tmux.

## Compute devices

Install `training` for the locked PyTorch CUDA build on Linux, or `training-cpu` for CPU development and CI. Use `uv run --no-sync` after installation to reuse the selected extras. [PyTorch installation](https://pytorch.org/get-started/locally/)

```bash
uv sync --locked --group dev --extra training --extra ogbench
uv run --no-sync wr devices
```

The defaults in `configs/compute.toml` use `platform = "auto"` and `gpus = "all"`. Lightning uses all visible GPUs when CUDA is available and falls back to CPU on CPU-only hosts. Explicit GPU selections report an error if the requested devices are unavailable. Use `platform = "cpu"` for a CPU run.

Copy the configuration to `local-file/compute.toml` for a machine-specific override. An explicit `--compute-config` takes precedence over `WR_COMPUTE_CONFIG`, which takes precedence over the repository default. For a two-GPU run, a local file can contain:

```toml
[compute]
platform = "gpu"
gpus = [0, 2]
```

```bash
uv run --no-sync wr --compute-config local-file/compute.toml devices
```

Indices are zero-based within any existing `CUDA_VISIBLE_DEVICES` list. The configuration never expands that list. With no launcher mask, the default CUDA ordering is PCI bus order. CUDA renumbers the selected devices inside the process, and the report includes the effective visibility mask. Add the same global flag before any experiment command, or export `WR_COMPUTE_CONFIG` for a tmux session.

The completion predictor, route flow and GCBC trainer use Lightning's single-host DDP. Batch size is global, so each update uses the same examples on one or more devices. Run manifests record the framework, backend, device count and visibility mask. Simulator rollout loops execute serially. [Lightning distributed strategies](https://lightning.ai/docs/pytorch/stable/reference/accelerators/gpu_intermediate)

## Configure a completion model

`scene-regions` accepts `--config PATH` after the subcommand. A TOML `[model]` table overrides the command's defaults. Explicit command-line options take precedence. The run manifest saves the resolved settings alongside the dataset and split information. `configs/scene/completion-smoke.toml` uses two optimizer updates per stage to check the training path.

Both model families accept `width`, `latent_size`, `batch_size`, `learning_rate`, `seed`, `predictor_val_every` and `predictor_patience`. For the continuous model, use `history`, `queries`, `windows`, `codec_updates`, `predictor_updates`, `flow_updates` and `candidates`. Its batch size sets the codec and predictor batches. Each task supplies its public input and goal format through its adapter.

The continuous model's `representation` sets how the observation encoder is trained before the predictor and flow are fitted on its frozen encodings. `reconstruction`, the default and the setting of every earlier run, reconstructs observations, so latent distance weighs every feature whether or not it matters to the task; in Scene the arm accounts for most of it although the success test ignores the arm. `predictive`, used by `scene-regions`, trains the encoder as in JEPA to predict the encodings of masked future states from the encoded context, with an exponential-moving-average target encoder and a variance-covariance regularizer (`variance_weight`). It adds outcome supervision (`outcome_weight`, default 10): on `outcome_pairs` archive segments labeled by the task's own success test, the probability of reaching the goal within the budget is a learned function of the budget minus the latent distance from the state to the goal, so states the test cannot tell apart are pulled together. A decoder is then fitted on the frozen encoder for diagnostics. `configs/scene/completion-predictive.toml` matches the scaled recipe with a predictive encoder. Saved runs without these settings load as reconstruction encoders.

## Select a predictor checkpoint

The predictor monitors `val_latent_mse`, the mean squared error at valid masked query positions in fixed development windows encoded by the frozen codec. Set `--predictor-val-every` to change the default interval of 200 updates and `--predictor-patience` to change the default of five validation checks without improvement. The update budget caps training. A budget shorter than the interval is validated at its last update. [Lightning EarlyStopping](https://lightning.ai/docs/pytorch/stable/optional-api/api/lightning.pytorch.callbacks.EarlyStopping)

The predictor checkpoint directory contains `best.ckpt`, selected by validation error, and `selection.json`, which records the best score, the selected update, the actual final update and the stop reason. Continuous benchmarks use the best predictor's forecasts to fit the route generator. Test rollouts stay outside checkpoint selection. [Lightning ModelCheckpoint](https://lightning.ai/docs/pytorch/stable/optional-api/api/lightning.pytorch.callbacks.ModelCheckpoint)

## Resume training

Each stage writes Lightning checkpoints and CSV metrics under `checkpoints/<stage>/` in the run directory. `last.ckpt` records the latest saved training state, and `final.ckpt` marks completion. Predictor stages save progress at validation checks and restore the best weights when completed. Pass `--resume PREVIOUS_RUN` with the original data and settings and a new `--out` directory. Interrupted stages recover optimizer and callback state, and evaluation runs after training.

Add any non-default flags from the original run to the resume command. Frozen runs read `weights.pt`. Resumption with optimizer state uses a Lightning checkpoint from the same training recipe. [Lightning checkpoint format](https://lightning.ai/docs/pytorch/stable/reference/common/checkpointing_basic)

## Run state-based OGBench Scene

Install the locked `ogbench` extra and select a Lightning training extra. With the default compute configuration, `wr devices` reports the selected backend and all visible GPUs. The Scene executor and completion model both use the same Lightning training path. Evaluation steps the MuJoCo environment on the host. [Compute configuration](#compute-devices)

```bash
uv run --no-sync python -c 'import ogbench; ogbench.download_datasets(["scene-play-v0"], dataset_dir="results/datasets/ogbench")'
```

The pipeline runs in stages, each reusing the previous run: `scene-executor` → `scene-regions` → `scene-options` (abstract world model, realizer, offline value) → `scene-route-executor` → `key-chain`. The tmux scripts in `local-file/scripts/` launch each stage with the kept settings.

`scene-v0` supplies a 40-feature public state, five continuous action coordinates and five goal configurations involving the cube, drawer, window and locks. Every arm reuses exactly the same seeded start and goal. Each rollout stops on the official success event or the 750-action limit. Use `--task 4` to isolate the cube-in-drawer task, `--eval-steps` to shorten a smoke test, and `--eval-split test` after fixing the experiment recipe. [OGBench Scene](https://seohong.me/projects/ogbench/#scene) · [Dataset and task protocol](https://github.com/seohongpark/ogbench)

Repeat `--task` to evaluate selected goals with one set of trained weights. `--task 4 --task 5` evaluates the drawer and rearrangement goals using the same controller and planner.

### Qualify a value-based Scene executor

The behavior-cloned executor above reaches no official Scene goal. `scene-executor` trains goal-conditioned implicit V-learning (GCIVL) as in OGBench: two expectile value heads toward `r + γ V̄(s', g)` with `r = 0` at the goal and −1 elsewhere, a Polyak target, and advantage-weighted regression of the actor with temperature 10. Value goals mix the current state, a geometric later state and a random state with probabilities 0.2, 0.5 and 0.3. Actor goals are uniform later states of the same trajectory. The networks use three layer-normalized hidden layers of 512 units and batches of 1024 raw observations. [OGBench GCIVL](https://github.com/seohongpark/ogbench/blob/master/impls/agents/gcivl.py)

```bash
uv run --no-sync wr scene-executor --seed 7 --updates 1000000 \
  --eval-repeats 20 --eval-workers 20 --out "$run_dir/executor-7"
```

The executor tracks the official goal observation from each seeded reset until the native success event or 750 actions. `summary.json` reports success by task and the value at goals 1, 10, 50 and 200 steps ahead in validation trajectories. One update takes about 17 ms on an RTX 2080 Ti, so a million updates take about five hours.

### Compare region goals with point goals in Scene

This is closed-loop E1 on official Tasks 4 and 5. A qualified `scene-executor` run supplies the GCIVL executor, which pursues observation targets and the terminal goal. `scene-regions` trains a latent completion model with the span set to the 750-action limit, a region decoder on 20,000 training windows, and a latent-goal GCIVL whose goals are frozen encodings of archive observations. Arrival thresholds are calibrated to equal recall on validation windows.

```bash
uv run --no-sync wr scene-regions --executor "$executor_run" --out "$run_dir/regions" \
  --config configs/scene/completion-scaled.toml --region-updates 20000 \
  --region-width 512 --region-batch-size 512 --eval-workers 48
```

The observation arms hand decoded states or region realizations to the frozen executor. The latent arms hand `z` to the latent-goal executor. Native arrival at a declared target applies the official scene predicate and a 4 cm end-effector match after projecting the target's button states onto one-hot values. Scene has no privileged path planner, so direct execution is the only bound. A target makes progress when more of the cube, drawer, window and two buttons match the goal in the target than in the current observation. Region supports are log densities, which avoids underflow in the 40-feature observation and leaves quantile-calibrated decisions unchanged.

`--models` reuses the world model, decoder and latent executor of an earlier run with the same recipe, so evaluation settings can change without retraining. `summary.json` reports every arm overall and by task. A smoke run uses `--config configs/scene/completion-smoke.toml --latent-updates 2 --region-updates 2 --decoder-windows 8 --eval-repeats 1 --sample-repeats 1`.

### Plan with latent options in Scene, with the Transformer backbone

`configs/scene/transformer.toml` selects the token encoder, causal predictor and DiT flow ([model architecture](model_architecture.md#modules)). Pool latent goals and value inputs by their slots:

```bash
uv run --no-sync wr scene-regions --executor results/scene-executor-dev.v8X3cF/seed-7 \
  --config configs/scene/transformer.toml --latent-normalize-goals \
  --latent-success task --latent-goal-slots 4 --task 4 --task 5 --out results/scene-regions-tf
uv run --no-sync wr scene-options --regions results/scene-regions-tf --posterior --value-slots 4 \
  --out results/scene-options-tf
```

### Plan with latent options in Scene

This option planner reuses the world model and latent-goal executor of a `scene-regions` run, and that run's `scene-executor` run for `direct`. It fits the option value on hindsight options from the Scene archive, whose terminal success is the official scene predicate, and corrects it online. Training resets cycle over the evaluated tasks with seeds from 63001, between the development and test ranges, and each round reports the environment steps it used.

```bash
uv run --no-sync wr scene-options --regions "$regions_run/seed-7" --out "$run_dir/scene-7" --eval-workers 32
```

The default tasks are 2 to 5 with 20 development resets each. There is no oracle, so the arms are `direct`, `direct_latent`, both values with and without faster routes, and the three ablations. `summary.json` reports every arm overall and by task. `--trained` reuses both values of an earlier run with the same value recipe and world model, and `--offline-from` reuses only the offline value and repeats the online correction. To measure transfer to new tasks, `--train-task` (repeatable) plays the online rounds on other tasks than the evaluated `--task`s, and `--online-from RUN` keeps that run's offline value and continues its online value with new rounds, without its attempts, so a correction on some tasks can be carried to others with a given number of resets. A smoke run uses `--task 2 --eval-repeats 1 --value-updates 2 --value-options 64 --samples 2 --online-rounds 1 --online-episodes 2 --online-updates 2`.

### Plan with two modules

`--abstract`, in `scene-options`, keeps the full world model and the latent-goal executor (of `--regions`, or of `--world-model` with `--reuse-executor`) and adds two models ([architecture](model_architecture.md#two-modules)): an abstract world model whose encoder is also trained for invariance between states the success test cannot tell apart (`--invariance-weight`, default 10; `--abstract-outcome-pairs`, default 2,000,000), and a path model that generates full-latent paths to a goal given in the abstract latent. Values, candidates and the goal are then abstract latents, and the executor follows the path to each chosen subgoal; the goal is still pursued by its full encoding, so `direct_latent` replays the one-module run. Both models are saved in `world-models.pt` and recorded under `abstraction` in the manifest; `--trained`, `--offline-from` and `--online-from` reuse them and need `--abstract` exactly when the reused run has them.

```bash
uv run --no-sync wr scene-options --regions results/token-dev.9MdCKL/models/scene-7 --abstract \
  --goal-head --continuation policy --trial-share 0.2 --value-slots 4 --out results/scene-two-modules
```

Training both models in Scene adds about two to three hours to a run.

`--abstract-across-draws` (default 20,000,000) adds invariance pairs of any two archive states the success test cannot tell apart, kept up to the number of within-episode pairs, so the abstract latent also ignores what never changes within an episode (in Scene, the cube's orientation); 0 keeps within-episode pairs only. `--region-executor` (Scene) replaces the path model and the latent executor with a GCIVL executor on abstract goals, trained after the abstract world model (`--region-executor-updates`, default 1,000,000, about 12 hours in Scene) or reused with `--region-executor-from DIR` when DIR holds `region-executor.json` for the same abstract world model. `--arrival p` ends a sampled subgoal when the abstract outcome head judges it reached with probability at least `p`. The path model and the region executor are ablations of the method's state-space realization ([method](latent-subgoal-research.md#the-method)).

```bash
uv run --no-sync wr scene-options --regions results/token-dev.9MdCKL/models/scene-7 \
  --offline-from results/scene-two-modules --abstract --region-executor --arrival 0.9 \
  --goal-head --continuation policy --trial-share 0.2 --value-slots 4 --online-rounds 0 \
  --out results/scene-region-executor
```

`--realize` (Scene, with `--abstract`) realizes each chosen subgoal in the state space: a flow generates 16 keyframes from the current state into the region, and a tracker moves toward the next keyframe, regenerating every `--realize-replan` steps (default 16; 0 never). The goal is still pursued by the latent-goal executor from its full encoding. No path model is trained. The realization model and tracker are trained after the abstract world model (`--realize-flow-updates`, `--realize-tracker-updates`, default 100,000 each, about 1.5 hours in Scene) or reused with `--realize-from DIR` when DIR holds `realizer.json` for the same abstract world model. `--abstract-from DIR` reuses the abstract world model in `DIR/world-models.pt`, trained on the same full model with the same settings, in a run that fits its own values.

```bash
uv run --no-sync wr scene-options --regions results/token-dev.9MdCKL/models/scene-7 \
  --abstract --abstract-from results/region-across.oqbqoH \
  --realize --realize-from results/realization.ElY7yD \
  --goal-head --continuation policy --trial-share 0.2 --value-slots 4 --online-rounds 0 \
  --out results/scene-realize
```
### Evaluate the method on the Scene test split

The method's frozen Scene configuration chains four runs per training seed, each on one GPU. It uses the abstract world model, realization, the goal head, policy iteration, restored trials during training, and three online rounds on Tasks 2 to 5. Times are for one RTX 2080 Ti. [Method](latent-subgoal-research.md#the-method)

```bash
S=1; run=results/scene-seed-$S
uv run --no-sync wr scene-executor --seed $S --updates 1000000 --eval-repeats 20 \
  --out $run/executor                                                     # about 5 hours
uv run --no-sync wr scene-regions --seed $S --executor $run/executor \
  --config configs/scene/transformer.toml --region-updates 20000 --region-width 512 \
  --region-batch-size 512 --latent-normalize-goals --latent-success task \
  --latent-goal-slots 4 --task 4 --task 5 --eval-repeats 20 --out $run/regions   # about 15 hours
method="--abstract --realize --goal-head --continuation policy --trial-share 0.2 \
  --value-slots 4 --train-task 2 --train-task 3 --train-task 4 --train-task 5"
uv run --no-sync wr scene-options --regions $run/regions $method --online-rounds 0 \
  --task 1 --eval-repeats 1 --arms direct_latent --out $run/offline            # about 8 hours
uv run --no-sync wr scene-options --regions $run/regions $method --offline-from $run/offline \
  --online-rounds 3 --online-episodes 256 --task 1 --task 2 --task 3 --task 4 --task 5 \
  --eval-split test --eval-repeats 100 --eval-workers 16 \
  --arms direct direct_latent offline/fast_floor@0.001 online/fast@0.001 online/fast_floor@0.001 \
  --out $run/test                                                         # about 6 hours
```

The third run trains the abstract world model, the realization model and tracker, and the offline value; its one-start evaluation only completes the run. The fourth reuses them, runs the online rounds and evaluates once on 100 test resets per official task. `offline/fast_floor@0.001` uses the offline value alone, the setting comparable with offline methods. The `online/` arms add the online rounds, whose environment steps, including restored trials, `summary.json` reports per round. To evaluate saved values again without training, pass `--trained RUN` with the same method flags.

Evaluation follows OGBench's `impls/utils/evaluation.py`:

- Episodes reset to the official `task_id` goals.
- Success is the environment's `info['success']` at the last step.
- Episodes end on success or at 750 actions.
- The overall score is the unweighted mean over the five tasks.

The resets are seeded from 83001 so that every arm plays the same starts. OGBench draws its resets unseeded from the same distribution. Report the five-task score as mean ± standard deviation over training seeds, as OGBench does.

### Follow the chosen subgoal's whole route

The best offline result keeps the offline single-step planner and executes each chosen subgoal along its whole route with the route executor ([model](model_architecture.md#route-executor)). It needs a finished third or fourth run of the chain above, whose abstract world model, realizer and regions run it reuses; demonstrations and the success test come from the Scene adapter.

```bash
uv run --no-sync wr scene-route-executor --trained $run/test --out $run/route   # about 70 minutes on one GPU
uv run --no-sync wr scene-options --regions $run/regions $method --trained $run/test \
  --online-rounds 0 --realize-route $run/route --task 1 --task 2 --task 3 --task 4 --task 5 \
  --eval-split test --eval-repeats 100 --eval-workers 16 \
  --arms offline/fast_floor_route@0.001 --out $run/route-test
```

`offline/fast_floor_route@0.001` shares the random streams of `offline/fast_floor@0.001`, so the two make the same decisions until their executors differ. `--unweighted` trains the ablation without contribution weights.

### Plan over chains of key changes

The reachability baseline (`models/key_chain.py`, `planning/key_chain.py`; plan in `local-file/research_idea/key-chain-plan.md`). It reuses a `scene-options` run with the abstract world model and its `scene-route-executor` directory. It learns the reach probability `P(s, g)` from whole demonstrations, keeps as key points of a demonstration toward a goal only the settled states that raise `P` above every earlier point, trains a masked completion over these chains and a value of the whole chain, fine-tunes the completion toward the fills the value rates highest, and plans with the completion's chains only.

```bash
uv run --no-sync wr key-chain --env scene --trained results/reach-abstract/scene-7/offline \
  --route results/reach-abstract/scene-7/route --executor-from results/key-chain/scene-7 \
  --eval-repeats 60 --eval-workers 16 --out "$(mktemp -d results/key-chain-scene-7.XXXXXX)"
```

`local-file/scripts/run_key_chain_v3.sh` describes the historical v3 runs. The later uniform-budget fix changes value training. Use a separate output path and record the revision when comparing versions. `--models-from` reuses trained chain models and `--executor-from` a trained chain-segment route executor.

### Run the method on other manipulation tasks

`scene-executor`, `scene-regions`, `scene-options` and `scene-route-executor` take the task through its adapter with `--env` (default `scene`). The method's settings stay those of Scene. `cube-double` (OGBench Cube Double, 500 actions) has its own success test: every cube must be within 4 cm of its place in the goal. It also has its own tokenizer, set in `configs/cube/transformer.toml`. The region arms of `scene-regions` use Scene's arrival rules, so other tasks train the models with `--eval-repeats 0`. The dataset downloads like Scene's:

```bash
uv run --no-sync python -c 'import ogbench; ogbench.download_datasets(["cube-double-play-v0"], dataset_dir="results/datasets/ogbench")'
S=7; run=results/cube/cube-$S
method="--env cube-double --abstract --realize --goal-head --continuation policy --trial-share 0.2 \
  --value-slots 4 --train-task 2 --train-task 3 --train-task 4 --train-task 5 --online-rounds 0"
tasks="--task 1 --task 2 --task 3 --task 4 --task 5"
uv run --no-sync wr scene-executor --env cube-double --seed $S --updates 1000000 \
  --eval-repeats 20 --eval-workers 16 --out $run/executor
uv run --no-sync wr scene-regions --env cube-double --seed $S --executor $run/executor \
  --config configs/cube/transformer.toml --region-updates 20000 --region-width 512 \
  --region-batch-size 512 --latent-normalize-goals --latent-success task \
  --latent-goal-slots 4 --eval-repeats 0 --out $run/regions
uv run --no-sync wr scene-options --regions $run/regions $method $tasks --eval-repeats 20 \
  --eval-workers 16 --arms direct direct_latent offline/fast_floor@0.001 --out $run/offline
uv run --no-sync wr scene-route-executor --env cube-double --trained $run/offline --out $run/route
uv run --no-sync wr scene-options --regions $run/regions $method --trained $run/offline \
  --realize-route $run/route $tasks --eval-repeats 20 --eval-workers 16 \
  --arms offline/fast_floor_route@0.001 --out $run/route-dev
```

## Paired route deletion

Use a completed key-chain run and the files referenced by its manifest. This CPU evaluation requires no demonstration reload or training. Run from the repository root. Choose a fresh output directory.

```bash
uv run --no-sync wr route-deletion --env scene \
  --source results/key-chain-v3/scene-7 --out results/deletion-scene-7 \
  --eval-repeats 2 --eval-workers 10
```

Use `--env cube-double` with the matching source. Repeat `--task` to select individual official tasks. The default is all five. Only development seeds are available. The frozen weights determine the model version. In particular, v3 weights retain the full-budget value saturation discovered before the training fix.

The evaluator samples one first route and saves it before measuring outcomes. Each arm starts with a fresh policy, the same observation and goal, identical primitive-action budget and the original policy random streams. Only the first instruction changes. Later replanning follows the original rule and may occur at different times.

- **full** injects the saved intermediates. **replay** independently runs the unmodified planner. If the actions, observations, step count or terminal outcome differ, the run fails.
- **direct** supplies only the final goal on the first decision. Later replanning is still allowed. This measures the effect of the initial instruction. Always pursuing the goal is a separate baseline.
- **drop-i-j** removes the half-open interval [i, j). All singleton deletions are run. Use `--all-spans` to include adjacent groups. Deleting the whole sequence reuses direct. With zero intermediates the direct and full arms are identical by construction.
- The executor accepts eight targets including the terminal goal. Routes beyond that capacity are recorded as exclusions before rollout. This prevents dropping a target from changing which earlier points fit. Interpret all metrics conditional on eligibility.

`manifest.json` identifies checkpoints, the source run and reset roster. Each `task-<task>-<seed>.json` records the original ordered targets, span indices, pre-outcome predictions, action and observation digest, step counts, termination, decisions, switches and model calls. A route call counts a keyframe generation, a planner call counts a proposal and scoring round. The initial shared proposal and diagnostic scores are separate from rollout calls. Use the completed `summary.json` to distinguish finished runs from partial records.

The paired effect is full success minus success after deletion. `uniform_loss` averages that difference over every singleton in each nonempty route. The ranking comparisons require at least two points. They measure the extra success lost by deleting the highest-ranked point compared with uniform deletion. Positive means the ranking identified a more useful instruction. Ties are averaged. Scores are consecutive differences in predicted goal reachability (`reach_gain`), full minus deleted chain value (`value_loss`), and the first and last positions. Longer spans are grouped by width.

Average eligible starts within each task, then average eligible tasks equally. The summary reports denominators and a paired 2,000-resample bootstrap interval within tasks when all contributing tasks have at least two starts. Tiny pilots cannot establish a ranking even when this interval collapses. Report each training seed separately. The interaction totals include the replay control.

## Train and evaluate trajectory JEPA

Use a source directory containing the matching [abstract world model](#plan-with-two-modules) in `offline/` and [route executor](#follow-the-chosen-subgoals-whole-route) in `route/`. Keep the referenced abstract weights, Same detector, rest statistics, route executor and tracker. This command no longer needs the regions run or a GCIVL checkpoint. Legacy world-model bundles are still read and hashed in full. The raw train and validation archives are required for training. A saved model can be replayed with its frozen sources and no archive reload.

```bash
uv run --no-sync wr trajectory-jepa --env scene \
  --source results/reach-abstract/scene-7 --out results/trajectory-scene \
  --episodes 32 --windows 8192 --updates 500 --batch-size 64 \
  --eval-offset 60 --eval-repeats 1
```

Use `--env cube-double` with the matching source and a fresh output directory. The example trains only the new modules on the first 32 play episodes. The frozen encoder, change detector and executor already used the larger archive and terminal supervision. Masks and losses are described in the [architecture](architecture.md#trajectory-completion). Development episodes never supply training labels.

New training manifests record `initialization_seed`. The planner now takes that seed immediately before construction so loading frozen modules cannot shift its random initialization. The same seed on revisions without this field can yield different initial weights. Use saved checkpoints to replay older runs and train both arms on the same revision for new comparisons.

- `--imitation-only` leaves the whole-route scorer in place and disables its guidance of the proposal during training. Match the model seed, windows, budget, draws, source checkpoints and resets in this comparison. Keep the two outputs separate.
- `--draws 2` uses one candidate at every length and an additional draw per nonempty length of capacity, allocated by the length model. Each decision can propose a second pool with the previous suffix fixed.
- `--eval-repeats 0` (default) trains only. Positive counts run the same development resets under goal-only and planned execution. Use `--task` for individual tasks. `--eval-offset` skips that many seeds from the beginning of the development split.
- The run writes `trajectory.pt`, `manifest.json`, `summary.json` and one record per evaluated task and reset. Offline Brier error measures agreement with play outcomes. Shuffling the routes across windows is a diagnostic. Masked MSE compares prediction against normalized latent targets. Report closed-loop terminal success separately.
- Use `--reuse` to evaluate a trained model on additional starts. Use the original source directory. Only the new evaluation records are stored in the second directory.

```bash
uv run --no-sync wr trajectory-jepa --env scene \
  --source results/reach-abstract/scene-7 --reuse results/trajectory-scene \
  --out results/trajectory-scene-extra --eval-offset 61 --eval-repeats 1
```

## Test route ranking and candidate coverage

Use a fitted [trajectory JEPA](#train-and-evaluate-trajectory-jepa) run. Its manifest must point to the original frozen sources. No play archive, training updates or simulator snapshots are used. Pick a fresh output directory and unused development offsets.

```bash
OMP_NUM_THREADS=1 uv run --no-sync wr route-ranking --env scene \
  --trained results/trajectory-scene --out results/ranking-scene \
  --eval-offset 100 --eval-repeats 2 --draws 1 --screen 1 --trials 1 --eval-workers 4
```

Use the matching trained directory for `--env cube-double`. Each task gets `--eval-repeats` resets, optionally restricted by repeated `--task`. For each reset, freeze the first proposal pool, scores and controls before any rollout. The policy sees the initial public observation, goal and full budget. Every arm uses the same frozen route executor and tracker. Keep the complete instruction fixed through the episode. The follower still refreshes keyframes every 16 actions. This isolates the initial instruction and leaves suffix repair and high-level switching out of the comparison.

- **Ranking.** Compare the highest score (`top`) against the empty route (`direct`) and the exact mean of the candidate outcomes including direct (`uniform`). Within each evaluation repeat, `pair_accuracy` compares every successful route to every failed route, awarding half credit to ties. Average informative repeats within starts and eligible starts within tasks. Check the denominators, since all-success and all-failure repeats supply no pairs.
- **Coverage.** Use `--screen` controller draws to select the route with the most successes. Prefer direct on a tie, then break remaining ties with a separate seed. Report that choice (`selected`) only on independent `--trials` draws. This evaluator can spend extra interactions to identify promising instructions. A small screen can miss good routes. Its result neither measures deployable policy performance nor bounds the best possible route.
- **Order and content.** Take the highest-scoring route with at least two intermediate targets. Reverse only its intermediates and separately resample a route at its length with an independent proposal seed. Evaluate both on the same trial draws. They cannot win selection or enter `uniform`. The anchor was chosen by score, so a positive predicted margin alone is weak evidence.
- **Cost.** With seven available slots, the pool contains N = 1 + 7 × draws routes. Each start costs N × screen + (N + 2) × trials episodes. One draw per length gives eight candidates and eighteen episodes at the settings above. The default two draws give fifteen candidates. Use multiple screening and evaluation draws for stronger comparisons.
- **Records.** Read the checkpoint hashes and protocol in `manifest.json`. Each task/start directory contains `pool.json` (direct first, then generated candidates, then reversed and resampled controls), `route-I.json` with outcomes, steps and keyframe calls, and `paired.json` with selected indices and effects. `summary.json` separates interaction counts, task means and paired contrasts. Intervals resample starts within tasks conditional on the checkpoint and realized controller draws. Few starts can give degenerate intervals. Keep different training seeds separate.

## Sparse completion

Compare three [training target choices](architecture.md#sparse-completion) with a common frozen source and identical random streams. Use fresh output directories. Each run performs `--updates` endpoint updates followed by the same number of ordinary trajectory updates.

```bash
for env in scene cube-double; do
  for mode in predictive random full; do
    uv run --no-sync wr trajectory-jepa --env "$env" \
      --source "results/reach-abstract/$env-7" --out "results/sparse-$env-$mode" \
      --episodes 32 --windows 8192 --updates 500 --batch-size 64 --seed 7 \
      --change-targets "$mode"
  done
done
```

`predictive` uses the selected sequence. `random` samples uniformly without replacement at the selected count in each window and preserves order. `full` keeps all sampled pre-hit candidates. All three disable value guidance. Omit `--change-targets` for the original training procedure. Use `--reuse` alone to replay an existing checkpoint.

- `selector.pt` is a snapshot before gap training. Use `trajectory.pt` for deployment and [fixed-instruction evaluation](#test-route-ranking-and-candidate-coverage).
- `train-changes.npz` and `val-changes.npz` contain archive row indices and the three masks on successful hindsight windows. Apply each mask to `middle` to recover the original rows. The validation masks serve only for analysis.
- `summary.json` reports endpoint errors and counts in `selection`. Check full against empty before interpreting compression. The predictive and random arms both use the endpoint to choose the count. Compare actual success with the same conditional flow controller, goal-only instruction, action budget and controller draws. Matching counts in training does not force equal route lengths at inference.

## Unified world model

Use the same frozen source as the [trajectory model](#train-and-evaluate-trajectory-jepa) and a fitted reference checkpoint. [Learning objective and assumptions](architecture.md#unified-world-model-experiment)

```bash
uv run --no-sync wr unified-jepa --env scene --source results/reach-abstract/scene-7 \
  --episodes 32 --windows 8192 --updates 500 --batch-size 64 --seed 7 \
  --out results/unified-scene

OMP_NUM_THREADS=1 uv run --no-sync wr unified-eval --env scene \
  --trained results/unified-scene --reference results/trajectory-scene \
  --out results/unified-scene-dev --eval-offset 120 --eval-repeats 2 \
  --samples 2 --eval-workers 4
```

Change the environment and all checkpoint paths together for Cube Double. Use fresh output directories. Training needs the original play archives. It saves `unified.pt`, the resolved manifest, masked completion error and multi-step validation errors under recorded and shuffled action sequences. Persistence copies the initial latent. The diagnostic uses the same starts across horizons supported by the archive. Evaluation uses the task action limit.

**Meaning of `direct` in `unified-eval`.** Route 0 sends the encoded final goal alone to the same conditional flow executor and tracker as every other route. The instruction stays fixed while the executor refreshes keyframes every 16 actions. Read its actual environment outcome from `route-0.json`. This arm bypasses route selection. The older Scene options experiment named the raw-goal GCIVL policy `direct`. Changing controllers confounds any estimate of the benefit of subgoals. Use route 0 as the matched baseline for the route planner and name the controller when reporting results.

Each start has one direct route, seven reference proposals with one draw per nonempty length and seven conditional means from the unified predictor. Before running any controller in the environment, freeze both rankers' scores on all 15 instructions. Each generator competes with direct inside its own pool of eight. Compare `reference_critic`, `reference_imagine`, `unified_critic` and `unified_imagine`. The first word identifies the generator. The second identifies the ranking method. The imagination score requires additional model calls. This comparison measures execution under equal action budgets and equal candidate counts. It does not isolate weight sharing or match planning compute.

`--samples` controls imagined controller draws, shared across alternatives and separate from actual execution. Keep task order, offset and batch composition fixed for exact replay of those draws. Each instruction is executed once on the same public reset and controller stream. No high-level switches occur. `*_same_length` measures agreement on pairs with equal length and different execution outcomes, giving half credit to ties. Average pairs within starts and eligible starts within tasks. Check sample counts and paired intervals in `summary.json`. The 15 outcomes and pre-execution scores are retained under each task and seed. These are development diagnostics only.
