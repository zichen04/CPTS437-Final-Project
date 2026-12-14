# CPTS 437 Final Presentation Context

This document is a ground-truth companion for building the final presentation. It
uses only values saved in the repository, source code, or explicitly verified
workspace experiments. It does not claim that a value was measured when the raw
files do not record it.

## 1. Project Overview and Research Question

### Problem and environment

The project investigates **sample efficiency and final performance in
sparse-reward robotic manipulation** using panda-gym environments running over
PyBullet.

The original project question was:

> How do learned dynamics models and curiosity-driven exploration models improve
> learning efficiency in a sparse-reward robotic reaching task?

The repository begins with `PandaReach-v3`, which is an easy arm-reaching task,
and later moves to `PandaPush-v3`, a harder task that requires moving the object
to a target. The project tracks success against real environment steps and also
records wall-clock time.

### Scope evolution

- **Milestone 2 plan:** SAC baseline, SAC plus Random Network Distillation
  (RND), a learned-dynamics/MBPO-inspired approach, and SAC plus Hindsight
  Experience Replay (HER).
- **Initial implementation:** PPO baselines and a prediction-error curiosity
  prototype.
- **Later implementation:** SAC baseline, SAC + RND, and SAC + HER in
  `src/project_437_set-up1.py`.
- **Implemented dynamics status:** The repository and README explicitly state
  that the code **does not implement MBPO** or full learned-dynamics rollouts.
  It does not contain a claimed model-based implementation in the final
  experiment script.
- **Task progression:** PandaReach produced apparently saturated Reach
  prototypes, then work moved to PandaPush for a more demanding manipulation
  benchmark.

## 2. Methods and Implementation Summary

### SAC baseline

The SAC implementation uses Stable-Baselines3's `"MultiInputPolicy"` for
goal-conditioned dictionary observations.

**Current default hyperparameters**

| Setting | Default |
|---|---:|
| Policy/network | Two hidden 256-unit layers: `[256, 256]` |
| Replay buffer | `1,000,000` |
| Batch size | `256` |
| Learning rate | `0.001` |
| Gamma | `0.95` |
| Tau | `0.05` |
| Learning starts | `1,000` |
| Train frequency | `1` environment step |
| Gradient steps | `1` per training event |
| Device | `auto` |
| RND beta | `0.1` |

These defaults are exposed by `parse_args()` and saved to `config.json`.

**Earlier lightweight configuration**

Older SAC runs used 64-unit networks, batch size 64, learning rate `0.0003`,
gamma `0.99`, tau `0.005`, replay buffers capped according to the budget, and
`train_freq=8`. The old result folders generally do not record these exact
values in `config.json`, but the source/config evidence for the 50,000-step runs
shows the older 8-step update cadence and 1,000-step learning start.

### SAC + RND

RND wraps the training environment and computes intrinsic novelty in addition
to sparse task reward.

- Target network: `observation_dim -> 64 -> 64 -> 32`, frozen and
  `requires_grad=False`.
- Predictor network: same architecture, trainable.
- The observation used for RND is only `obs["observation"]`; `desired_goal`
  is excluded.
- States are normalized online using running mean/variance, then clipped to
  `[-5, 5]`.
- Prediction error is mean squared difference between predictor and target
  output.
- Intrinsic reward is prediction error divided by reward-running-standard
  deviation, clipped to `[0, 5]`.
- Task reward plus RND reward is:
  `extrinsic_reward + beta * intrinsic_reward`.
- `beta` default: `0.1`.
- Predictor batch: 64 newly visited states.
- Replay stores the bonus at collection time; historical rewards are not
  recomputed.
- Target/predictor state and running statistics can be saved in `rnd.pt`.

Source: [src/project_437_set-up1.py](src/project_437_set-up1.py), `RNDWrapper`.

### SAC + HER

HER uses Stable-Baselines3 `HerReplayBuffer`:

- Number of sampled goals per real transition: `4`
- Goal-selection strategy: `"future"`
- The replay buffer recomputes sparse rewards with the environment's
  `compute_reward`.
- HER is a separate method, not combined with RND.
- HER warm-up must contain at least one complete episode. The CLI rejects
  `--learning-starts` below the environment's episode limit.
- At `n_sampled_goal=4`, 80% of replay batches are virtual/HER samples.

### Engineering and evaluation details

- Environment reward: `reward_type="sparse"`.
- No rendering is used.
- Success is `info["is_success"]` at the terminal/final step of an episode.
- Periodic checkpoints use 20 episodes by default, including step zero.
- Final held-out evaluation defaults to 50 episodes, but major HER Push runs
  used 100 episodes.
- Periodic and final evaluations use task reward only, not RND bonus.
- The best model is selected by lexicographic `(success_rate, mean_return)`.
- Final and best policy models are saved as `.zip` files.
- Learning curves contain timesteps, elapsed time, mean return, return standard
  deviation, and success rate.
- `--workers > 1` uses `ProcessPoolExecutor` with Windows-safe spawn
  multiprocessing.
- Each worker has isolated seed/method output folders.
- The parent process alone creates and appends `comparison.csv`.
- `--threads` and environment variables `OMP_NUM_THREADS` /
  `MKL_NUM_THREADS` pin worker PyTorch thread use.
- Later runs support CPU, CUDA, or automatic device selection.
- Later runs add a no-action baseline using a zero float32 action on the exact
  same final episode seeds.

Evaluation-seed fix:

- Earlier runs used seeds `training_seed + 1000` and
  `training_seed + 10,000`, causing overlap for seeds 42, 43, and 44.
- Later runs assign blocks within an invocation from sorted training seeds:
  `checkpoint_seed = 1000 + seed_index * (eval_episodes + final_eval_episodes)`
  and `final_seed = checkpoint_seed + eval_episodes`.
- This makes the seed blocks disjoint within the invocation. A seed block is
  not necessarily disjoint from reset seeds or evaluation sets in another
  invocation.
- Final seed blocks are recorded in `config.json` and the comparison row.

Source: [src/project_437_set-up1.py](src/project_437_set-up1.py),
[tests/test_experiments.py](tests/test_experiments.py),
[README.md](README.md).

## 3. Master Results Tables

### PandaReach-v3 and earlier scope

There are no PandaReach-v3 result directories or completed PandaReach
comparison CSVs in the workspace. The following Reach values are legacy
prototype values or README scope information, not verified new SAC/RND/HER
results.

| Experiment | Environment | Steps | Method | Success | Mean return ± std | Configuration | Source |
|---|---|---:|---|---:|---|---|---|
| Initial Reach prototype | PandaReach-v3 | 100,000 | Baseline PPO | 100% | `-1.8 ± 0.7483` | Not recorded | [results/comparison.csv](results/comparison.csv) |
| Initial Reach prototype | PandaReach-v3 | 100,000 | Curiosity PPO | 100% | `-1.8 ± 0.7483` | Not recorded | [results/comparison.csv](results/comparison.csv) |

There is no repository evidence for exact reward type, environment variant,
evaluation episode count, algorithm hyperparameters, or separate seed count for
these Reach values.

### Earlier PandaPush PPO prototypes

| Experiment | Steps | Baseline PPO | Curiosity PPO | Mean return baseline ± std | Mean return curiosity ± std | Source |
|---|---:|---:|---:|---|---|---|
| One-seed Push pilot | 100,000 | 0% | 0% | `-50.0 ± 0.0` | `-50.0 ± 0.0` | [results/PandaPush-v3_seed42/comparison.csv](results/PandaPush-v3_seed42/comparison.csv) |
| Longer Push pilot | 500,000 | 20% | 0% | `-44.6 ± 10.9471` | `-50.0 ± 0.0` | [results/PandaPush-v3_seed42_steps500000/comparison.csv](results/PandaPush-v3_seed42_steps500000/comparison.csv) |

PPO hyperparameters, training settings, evaluation episodes, and no-action
baselines are not recorded in these legacy CSVs. Treat them as separate
prototype evidence, not SAC baselines.

### PandaPush SAC/RND/HER smoke and lightweight runs

| Folder | Methods | Steps | Seeds | Final episodes | Final success | Mean return ± std | No-action | Wall / training time |
|---|---|---:|---|---:|---|---|---|---|
| [results/PandaPush-v3_sac_steps2000_20261205_125529_419692](results/PandaPush-v3_sac_steps2000_20261205_125529_419692) | SAC, SAC+RND, SAC+HER | 2,000 | 42 | 3 | SAC 0%; RND 0%; HER 0% | `-50.0 ± 0.0` for each | Not recorded | 3.5–6.0 s wall |
| [results/PandaPush-v3_sac_steps2000_20261205_140300_428591](results/PandaPush-v3_sac_steps2000_20261205_140300_428591) | SAC+HER | 2,000 | 42 | 3 | 33.33% | `-33.33 ± 23.57` | 33.33% | 15.62 s wall; 12.36 s training |

The second 2,000-step run is a smoke test with only three episodes. It is not a
meaningful learning-performance estimate.

**Configuration for the lightweight 2,000-step run:**

- Environment: `PandaPush-v3`
- Reward: sparse
- Network: `[256, 256]`
- Batch: `256`
- Learning rate: `0.001`
- Gamma: `0.95`
- Tau: `0.05`
- Replay: `1,000,000`
- Train/gradient: `1/1`
- Device: CPU
- Thread count: `1`

### PandaPush SAC/RND/HER at 50,000 steps

#### Separate 50,000-step lightweight runs

| Run folder | Seed | Method | Success | Mean return ± std | Training / wall time |
|---|---:|---|---:|---|---|
| [results/PandaPush-v3_sac_steps50000_20261205_124349_035775](results/PandaPush-v3_sac_steps50000_20261205_124349_035775) | 42 | SAC | 8% | `-46.0 ± 13.5647` | 83.03 s / 94.86 s |
| Same folder | 42 | SAC+RND | 8% | `-46.0 ± 13.5647` | 92.43 s / 102.26 s |
| [results/PandaPush-v3_sac_steps50000_20261205_125040_907827](results/PandaPush-v3_sac_steps50000_20261205_125040_907827) | 42 | SAC+HER | 8% | `-46.0 ± 13.5647` | 139.66 s / 157.98 s |
| [results/PandaPush-v3_sac_steps50000_20261205_130710_456665](results/PandaPush-v3_sac_steps50000_20261205_130710_456665) | 42 | SAC+HER, train-freq=1, 100 episodes | 9% | `-45.5 ± 14.3091` | 289.11 s / 311.03 s |

The final seed-42 50,000-step HER result had a no-action baseline of 9/100 on
the manually verified same evaluation set, exactly matching the trained policy
on those episodes. This result is not included in the CSV, because that
no-action check was performed manually rather than by this implementation.

#### Three-seed 50,000-step lightweight run

Source:
[results/PandaPush-v3_sac_steps50000_20261205_125829_742363/comparison.csv](results/PandaPush-v3_sac_steps50000_20261205_125829_742363)

| Method | Seeds | Mean success ± pop. std | Mean return ± pop. std | Wall time by seed |
|---|---|---:|---|---|
| SAC | 42, 43, 44 | `8.0% ± 0.0%` | `-46.0 ± 0.0` | 147.85 s, 147.65 s, 113.72 s |
| SAC+RND | 42, 43, 44 | `8.0% ± 0.0%` | `-46.0 ± 0.0` | 158.20 s, 122.99 s, 122.95 s |
| SAC+HER | 42, 43, 44 | `8.0% ± 0.0%` | `-46.0 ± 0.0` | 146.97 s, 113.54 s, 95.69 s |

Configuration from
[results/PandaPush-v3_sac_steps50000_20261205_125829_742363/config.json](results/PandaPush-v3_sac_steps50000_20261205_125829_742363/config.json):

- Network `[64, 64]` in the actual lightweight implementation for these runs
- Batch size `64`
- Learning rate `0.0003`
- Gamma `0.99`
- Tau `0.005`
- Buffer size: implied/coded earlier limit, 100,000 or step-capped; not recorded
  in this config JSON
- Learning starts `1,000`
- Train frequency `8`
- Gradient steps `1`
- Device: CPU from execution evidence; this config was recorded before explicit
  device fields were added
- Workers `4`
- Threads `1`
- Final evaluation episodes `50`

No-action baselines were not recorded in this CSV.

### PandaPush SAC+HER 200,000-step strong runs

Common configuration for all three completed strong runs:

| Setting | Value |
|---|---|
| Environment | `PandaPush-v3`, sparse reward |
| Method | SAC + HER |
| Network | `[256, 256]` |
| Batch size | `256` |
| Learning rate | `0.001` |
| Gamma | `0.95` |
| Tau | `0.05` |
| Replay buffer | `1,000,000` |
| Learning starts | `1,000` |
| Train frequency | `1` |
| Gradient steps | `1` |
| Beta | `0.1` (not used by SAC+HER) |
| Threads | `1` |
| Final evaluation episodes | `100` |
| Periodic evaluation episodes | `20` |
| Evaluation frequency | `20,000` |
| Final seed block | 1020–1119 |

Each run used the final 100 episodes with seed block 1020–1119. The no-action
success rate was 7% in all three runs.

| Seed | Folder | Success | Mean return ± std | No action | Training / wall time |
|---:|---|---:|---|---:|---|
| 42 | [PandaPush-v3_sac_steps200000_20261205_140532_752738](results/PandaPush-v3_sac_steps200000_20261205_140532_752738) | 87% | `-14.95 ± 15.6188` | 7% | 2361.10 s / 2378.13 s |
| 43 | [PandaPush-v3_sac_steps200000_20261205_185619_186629](results/PandaPush-v3_sac_steps200000_20261205_185619_186629) | 89% | `-13.74 ± 14.18` | 7% | 6349.80 s / 6380.36 s |
| 44 | [PandaPush-v3_sac_steps200000_20261205_200459_112836](results/PandaPush-v3_sac_steps200000_20261205_200459_112836) | 94% | `-10.11 ± 10.7712` | 7% | 7442.31 s / 7470.02 s |

**Exact three-seed aggregate**

- Final success mean: **90.0%**
- Final success population standard deviation: **2.9439 percentage points**
- Final success sample standard deviation: **3.6056 percentage points**
- Mean return: **-12.9333**
- Mean-return population standard deviation: **2.0566**
- Mean-return sample standard deviation: **2.5188**
- Mean no-action success: **7.0%**

The wall-clock duration differences are not controlled speed measurements:
seed 42 used `device=auto` with no separate CUDA fallback recorded; seed 43 and
44 used `device=cpu` and some runs overlapped resource usage. The final source
config records CPU for seeds 43 and 44.

## 4. Learning Curve and Sample-Efficiency Summary

### Strong SAC+HER 200,000-step seed 42

Source:
[results/PandaPush-v3_sac_steps200000_20261205_140532_752738/seed42/sac_her/learning_curve.csv](results/PandaPush-v3_sac_steps200000_20261205_140532_752738/seed42/sac_her/learning_curve.csv)

| Real steps | Success |
|---:|---:|
| 0 | 5% |
| 20,000 | 5% |
| 40,000 | 20% |
| 60,000 | 25% |
| 80,000 | 50% |
| 100,000 | 65% |
| 120,000 | 80% |
| 140,000 | 100% |
| 160,000 | 95% |
| 180,000 | 95% |
| 200,000 | 95% |

Sample-efficiency milestones: first 50% at 80,000 steps; first 80% at
120,000; first 90% at 140,000; final held-out success 87%.

### Strong SAC+HER 200,000-step seed 43

Source:
[results/PandaPush-v3_sac_steps200000_20261205_185619_186629/seed43/sac_her/learning_curve.csv](results/PandaPush-v3_sac_steps200000_20261205_185619_186629/seed43/sac_her/learning_curve.csv)

| Real steps | Success |
|---:|---:|
| 0 | 5% |
| 20,000 | 5% |
| 40,000 | 25% |
| 60,000 | 50% |
| 80,000 | 60% |
| 100,000 | 60% |
| 120,000 | 75% |
| 140,000 | 90% |
| 160,000 | 90% |
| 180,000 | 95% |
| 200,000 | 80% |

First 50% occurred at 60,000 steps; first 90% at 140,000. The 20-episode
checkpoint at 200,000 declined to 80% after reaching 95% at 180,000.

### Strong SAC+HER 200,000-step seed 44

Source:
[results/PandaPush-v3_sac_steps200000_20261205_200459_112836/seed44/sac_her/learning_curve.csv](results/PandaPush-v3_sac_steps200000_20261205_200459_112836/seed44/sac_her/learning_curve.csv)

| Real steps | Success |
|---:|---:|
| 0 | 5% |
| 20,000 | 15% |
| 40,000 | 20% |
| 60,000 | 30% |
| 80,000 | 40% |
| 100,000 | 60% |
| 120,000 | 90% |
| 140,000 | 90% |
| 160,000 | 100% |
| 180,000 | 100% |
| 200,000 | 95% |

First 50% was reached by 100,000 steps; first 90% at 120,000. Seed 44 had the
strongest final held-out result, 94%.

### Lightweight 50,000-step checkpoint behavior

The major seed-42 50,000-step SAC, RND, and HER comparisons remained at 0%
success for all periodic 20-episode checkpoints in the available learning
curves. Their final held-out values were 8% for SAC, RND, and HER.

The later 50,000-step HER run with `train_freq=1` and 100 final episodes also
remained at 0% success at every 20-episode checkpoint from 0 through 50,000
steps, while the final 100-episode result was 9%.

Sources:

- [baseline SAC learning curve](results/PandaPush-v3_sac_steps50000_20261205_124349_035775/seed42/baseline_sac/learning_curve.csv)
- [SAC+RND learning curve](results/PandaPush-v3_sac_steps50000_20261205_124349_035775/seed42/sac_rnd/learning_curve.csv)
- [SAC+HER learning curve](results/PandaPush-v3_sac_steps50000_20261205_130710_456665/seed42/sac_her/learning_curve.csv)

## 5. Key Findings, Limitations, and Honest Caveats

### What worked

- Moving from lightweight SAC configurations to the `[256, 256]`,
  replay-1M, batch-256, update-per-step configuration materially improved
  SAC+HER on PandaPush.
- Across seeds 42, 43, and 44, the strong SAC+HER runs achieved a mean final
  success of 90%.
- Individual strong-run finals were 87%, 89%, and 94%.
- Each strong run exceeded the 7% no-action baseline on the same 100 final
  episode seeds.
- Learning curves show improvement from 5–15% near 0–20,000 steps to mostly
  80–100% before the final 200,000-step stage.
- Windows-safe process parallelism, seed/method isolation, and exact comparison
  row flushing were implemented and smoke-tested.

### What did not work

- The lightweight 50,000-step SAC, RND, and HER pilots remained at 8% final
  success, with 0% on their checkpoint curves.
- An earlier 50,000-step HER-only pilot with `train_freq=1` remained at 0% at
  all checkpoints and reached 9% in 100 held-out episodes.
- A no-action policy matched those lucky 9 episodes.
- The earlier 200,000-step run using the pre-strong-code configuration reached
  only 9% held-out success for seed 42. Its legacy config did not record
  network, replay, or other new hyperparameter fields; it did record
  `train_freq=1`.
- The model-based/MBPO component from the original plan was not implemented.
- No completed PandaReach-v3 SAC/RND/HER experiment appears in the repository.

### Important caveats

- Success in the 8%–9% lightweight runs was frequently indistinguishable from
  the no-action baseline or spawns that already began near success.
- Earlier final-evaluation seeds used `seed + 10,000`; seeds 42, 43, and 44
  did not have isolated blocks.
- Later strong runs fix evaluation block isolation and include a no-action
  baseline, but the three strong runs used separate wall-clock conditions:
  seed 42 was `auto`/CPU; seeds 43 and 44 were CPU; runs 43 and 44 occurred
  during separate or concurrent resource conditions.
- Wall-clock times should not be used as exact algorithm-speed comparisons.
  They include environment, training, periodic evaluation, saving, and host
  contention effects.
- The strong result is one method on one task across three training seeds.
  It is not a comparison of SAC, RND, and HER under the strong configuration.
- No strong-configuration SAC or SAC+RND 200,000-step result is saved.
- The 20-episode checkpoint curves are noisier than the 100-episode final
  evaluations; seed 43 illustrates a checkpoint decline at 200,000 despite its
  89% final result.

## 6. Incomplete, Failed, or Excluded Runs

### Empty/partial `comparison.csv` directories

| Folder | Why excluded |
|---|---|
| [PandaPush-v3_sac_steps200000_20261205_130435_649488](results/PandaPush-v3_sac_steps200000_20261205_130435_649488) | `comparison.csv` exists but has no rows; learning curves stop at 30,000 steps for seeds 42–44. |
| [PandaPush-v3_sac_steps50000_20261205_125705_892692](results/PandaPush-v3_sac_steps50000_20261205_125705_892692) | Empty final comparison; partial checkpoints exist. |
| [PandaPush-v3_sac_steps50000_20261205_125807_687696](results/PandaPush-v3_sac_steps50000_20261205_125807_687696) | Empty final comparison; partial checkpoints exist. |
| [PandaPush-v3_sac_steps50000_20261205_130641_592283](results/PandaPush-v3_sac_steps50000_20261205_130641_592283) | Empty final comparison; only a step-zero checkpoint exists for seed 42 in the learning curve. |

Do not cite these folders as completed experiments.

### Legacy directories whose configuration is incomplete

- [PandaPush-v3_seed42](results/PandaPush-v3_seed42)
- [PandaPush-v3_seed42_steps500000](results/PandaPush-v3_seed42_steps500000)
- [results/comparison.csv](results/comparison.csv)

These are legacy PPO or Reach/Push prototype tables. PPO hyperparameters,
episode count, evaluation seed scheme, and runtime settings are not recorded
in the CSV.

## 7. Available Visual Assets and Source Files

### Project-generated presentation assets

No project-generated plot, chart, GIF, MP4, SVG, or PNG image was found outside
the virtual environment. The `.venv` contains package-library assets, but those
are dependencies, not project presentation outputs.

No dedicated plots or recording scripts are present in the repository. The
available visual sources are:

- Learning-curve CSVs under each run folder.
- Comparison CSVs under each run folder.
- Saved policy `.zip` files and RND `.pt` files.
- Saved PPO evaluation `.npz` files.

### Strong SAC+HER assets

- Seed 42 learning curve:
  [results/PandaPush-v3_sac_steps200000_20261205_140532_752738/seed42/sac_her/learning_curve.csv](results/PandaPush-v3_sac_steps200000_20261205_140532_752738/seed42/sac_her/learning_curve.csv)
- Seed 42 model:
  [results/PandaPush-v3_sac_steps200000_20261205_140532_752738/seed42/sac_her/final_model.zip](results/PandaPush-v3_sac_steps200000_20261205_140532_752738/seed42/sac_her/final_model.zip)
- Seed 43 learning curve:
  [results/PandaPush-v3_sac_steps200000_20261205_185619_186629/seed43/sac_her/learning_curve.csv](results/PandaPush-v3_sac_steps200000_20261205_185619_186629/seed43/sac_her/learning_curve.csv)
- Seed 43 model:
  [results/PandaPush-v3_sac_steps200000_20261205_185619_186629/seed43/sac_her/final_model.zip](results/PandaPush-v3_sac_steps200000_20261205_185619_186629/seed43/sac_her/final_model.zip)
- Seed 44 learning curve:
  [results/PandaPush-v3_sac_steps200000_20261205_200459_112836/seed44/sac_her/learning_curve.csv](results/PandaPush-v3_sac_steps200000_20261205_200459_112836/seed44/sac_her/learning_curve.csv)
- Seed 44 model:
  [results/PandaPush-v3_sac_steps200000_20261205_200459_112836/seed44/sac_her/final_model.zip](results/PandaPush-v3_sac_steps200000_20261205_200459_112836/seed44/sac_her/final_model.zip)

### Source files

- [src/project_437_set-up1.py](src/project_437_set-up1.py) — training,
  evaluation, RND, HER, multiprocessing, and CLI implementation.
- [tests/test_experiments.py](tests/test_experiments.py) — RND, HER replay,
  evaluation, seed isolation, subprocess multiprocessing, and smoke tests.
- [README.md](README.md) — project scope, setup, methods, commands, and
  evaluation conventions.
- [requirements.txt](requirements.txt) — exact tested package versions.
- [results/](results/) — raw CSV, JSON, learning curves, models, RND state,
  and legacy PPO artifacts.

## 8. Repository and Testing History

The local branch history available in the workspace contains two commits:

1. `bd35d6e` — `Starter Python Pipeline`
2. `e248c9c` — `Set up repo structure`

No additional commits are available in the local log, and no GitHub PR or issue
was used as presentation evidence.

The repository test suite contains nine unit/integration tests covering RND,
evaluation, seed separation, hyperparameter validation, exact training budgets,
HER relabeling, and Windows spawn-process behavior. The last recorded test run
reported nine tests passing.
