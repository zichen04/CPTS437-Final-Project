# CPTS 437 Final Project: Efficient Learning for Sparse-Reward PandaReach

## Project question

How do learned dynamics models and curiosity-driven exploration models improve learning efficiency on a sparse-reward robotic reaching task?

We will start with `PandaReach-v3` in [panda-gym](https://github.com/qgallouedec/panda-gym), which simulates a Franka Panda arm. We will also attempt more challenging tasks in panda-gym time allowing. The environment generates experience during training; there is no fixed dataset. Our main measure is goal success rate versus real environment steps. We will also report wall-clock training time and variation across random seeds.

## Planned methods

| Method | Purpose | Starting point |
| --- | --- | --- |
| SAC | Common model-free baseline for continuous actions | Haarnoja et al., [Soft Actor-Critic](https://arxiv.org/abs/1801.01290) |
| SAC + RND | Add an intrinsic reward for unfamiliar observations | Burda et al., [Random Network Distillation](https://arxiv.org/abs/1810.12894) |
| SAC + learned dynamics | Use short predicted rollouts to supplement real experience | Janner et al., [Model-Based Policy Optimization](https://arxiv.org/abs/1906.08253) |
| SAC + HER | Provide a strong goal-conditioned sparse-reward comparison | Andrychowicz et al., [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) |

The model-based branch is MBPO-inspired, not a claim that we will reproduce the entire paper.

### Current implementation

- `python -m src.train` runs the original PPO baseline and forward-prediction-error curiosity comparison.
- `python -m src.dynamics_experiment` runs the supervised dynamics prediction pilot.
- `python -m src.sac_experiment` trains a SAC baseline, the existing curiosity method with SAC, or SAC using imagined transitions.

The original methods table describes the research plan. RND and HER are not
implemented. The original dynamics pilot completed the initial Colab run; the corrected model,
SAC integration and training notebook still need manual runtime validation.

## Repository layout

```text
.
├── README.md
├── requirements.txt          # Dependencies; pin versions after a tested Colab run
├── requirements-llm.txt      # Optional GPU inference dependencies
├── .gitignore
├── src/
│   ├── config.py             # Original PPO settings
│   ├── envs.py               # Shared environment creation
│   ├── evaluate.py           # Task-reward policy evaluation
│   ├── runtime.py            # Dependency and random-state records
│   ├── checkpoints.py        # Periodic recovery snapshots
│   ├── train.py              # Original PPO comparison
│   ├── dynamics_experiment.py # Prediction accuracy experiment
│   ├── sac_experiment.py     # SAC baseline, curiosity, or imagined rollouts
│   ├── llm_prompt.py         # Task and tensor contract for the LLM
│   ├── llm_generate.py       # Generate one saved policy initialization
│   ├── llm_experiment.py     # Matched random/LLM/controller SAC comparison
│   ├── llm_evaluation.py     # Isolated evaluations and interaction counts
│   ├── llm_colab.py          # Notebook command logs and result plots
│   └── methods/
│       ├── baseline.py       # PPO construction
│       ├── curiosity.py      # Prediction-error reward wrapper
│       ├── dynamics.py       # Next-state model and imagined transitions
│       ├── model_based.py    # Mixed replay and online model fitting
│       ├── tiny_policy.py    # Shared tiny actor and matched critics
│       └── llm_init.py       # Validated numerical weight proposals
├── configs/                  # Reserved; run settings currently use CLI arguments
├── notebooks/
│   ├── dynamics_colab.ipynb  # Prediction pilot
│   ├── training_colab.ipynb  # SAC policy training and learning curves
│   └── llm_colab.ipynb       # Generate/reuse weights and compare tiny policies
├── tools/
│   └── build_colab_bundle.py # Build ZIPs for notebook uploads
├── tests/                    # Focused checks to run manually
├── results/                  # Small final tables and figures for the report
└── docs/                     # Milestone drafts
```

## Train with Google Colab

Google Colab is our default training environment. The algorithms and evaluation logic live in Python files in `src/`; the notebook is a small launcher for setup, training commands, and plots. Shared code on GitHub can be cloned; the local dynamics pilot can be uploaded without pushing. Do not maintain a second copy of algorithms inside a notebook.

### Start a Colab session

1. Go to [Google Colab](https://colab.research.google.com/), choose **File > Open notebook > GitHub**, find this repository, and open the launcher notebook after it has been added. You can also use **File > Upload notebook** for a local `.ipynb` file.
2. Start with a standard CPU runtime. Try a GPU later only if a timed pilot shows that it improves throughput.
3. After the changes are on GitHub's default branch, the Python files can be cloned and installed in Colab:

```python
!git clone https://github.com/zichen04/CPTS437-Final-Project.git
%cd CPTS437-Final-Project
!python -m pip install -r requirements.txt
```

If the code is on a feature branch instead, clone that branch explicitly with
`git clone --branch feature/dynamics-rollouts https://github.com/zichen04/CPTS437-Final-Project.git`
after it has been pushed. Opening a notebook from GitHub does not automatically
download the repository's Python files. The upload workflow below works with local
changes and does not require a push.

## Dynamics pilot on `feature/dynamics-rollouts`

The dynamics pilot is separate from the starter PPO script. It collects real PandaReach episodes with random actions, splits complete episodes into training and held-out groups, trains a neural network to predict the next physical observation, derives the achieved goal from it, and chains predictions into imagined rollouts. It compares 1-, 3-, and 5-step prediction errors with a simple no-movement baseline. This experiment measures prediction accuracy; policy training is handled by the separate SAC experiment below.

From the repository root, after installing `requirements.txt`, the proposed manual command is:

```powershell
python -m src.dynamics_experiment --episodes 100 --epochs 40 --horizons 1 3 5 --seed 42 --output-dir runs/dynamics_seed42
```

The command writes `rollout_metrics.csv`, `run_summary.json`, and `dynamics_model.pt` under the output directory. `runs/` and model files are ignored by Git. The `model_goal_rmse` column measures predicted achieved-goal error; `unchanged_goal_rmse` is the no-movement comparison. Lower is better. Check the held-out window counts and inspect multi-step error before using the model for policy training.

For Colab **without pushing**, first run `python tools/build_colab_bundle.py --kind pilot`
from the local repository root. Then use `notebooks/dynamics_colab.ipynb` and the
generated `dynamics_colab_bundle.zip`:

1. Open [Google Colab](https://colab.research.google.com/) and choose **File > Upload notebook**. Select `notebooks/dynamics_colab.ipynb` from this repository folder.
2. Run the first code cell. When prompted, upload `dynamics_colab_bundle.zip` from the repository folder. It contains only the dynamics pilot files and `requirements.txt`; the teammate's PPO script is not needed.
3. Run the remaining cells in order. They install dependencies, mount Google Drive, run the experiment, and display the metrics. For a quick check, use the notebook's suggested 10-episode, 2-epoch setting.
4. Find `rollout_metrics.csv`, `run_summary.json`, `requirements.lock.txt`, and
   `dynamics_model.pt` in the fresh `MyDrive/CPTS437-Final-Project/runs/pilot_seed<seed>_<timestamp>/`
   folder printed by the notebook. Failed runs cannot display earlier results.

The zip is ignored by Git and stays on this computer. Rebuild it after changing the dynamics Python files; otherwise Colab will still run the older bundled version. Dependency versions are not yet pinned to a verified Colab runtime.

The corrected model predicts the physical observation once, then derives the
achieved goal from that prediction. Reach uses the robot position; Push, Slide,
and PickAndPlace use the object's position following the robot fields. The mapping
is checked against real transitions before fitting. Other task mappings must be
implemented explicitly. Earlier saved seed-42 results used the old redundant
prediction model and remain historical; rerun the pilot for corrected metrics.
Old dynamics checkpoints are not compatible with the corrected model format.

## SAC policy training with imagined experience

The new policy experiment uses the same SAC architecture, warm-up, real-step budget,
and one policy update per real step for baseline, curiosity, and dynamics runs.
The older PPO comparison remains available with `python -m src.train`.
The curiosity implementation currently uses forward-prediction error, not RND;
RND and HER in the planned-methods table are not implemented.

The dynamics method periodically fits the existing predictor on real replay data,
starts short imagined rollouts from real observations using the current policy,
and samples a configurable mixture of real and imagined transitions for SAC.
The default horizon is one step and the default training batch is 50% real data.
Imagined data is cleared whenever the dynamics model is refit. No additional
simulator steps are taken to generate imagined transitions. This is a deterministic
single-model experiment, without MBPO's ensemble or uncertainty estimates.

From the repository root, manually check each method with a small run first:

```powershell
python -m src.sac_experiment --method baseline --total-timesteps 1200 --learning-starts 500 --eval-freq 600 --eval-episodes 2 --output-dir runs/sac_baseline_smoke
python -m src.sac_experiment --method dynamics --total-timesteps 1200 --learning-starts 500 --eval-freq 600 --eval-episodes 2 --model-train-freq 500 --model-epochs 2 --rollout-starts 32 --output-dir runs/sac_dynamics_smoke
```

For a full comparison, use distinct output directories for each method and seed:

```powershell
python -m src.sac_experiment --method baseline --seed 42 --output-dir runs/sac_baseline_seed42
python -m src.sac_experiment --method dynamics --seed 42 --output-dir runs/sac_dynamics_seed42
python -m src.sac_experiment --method curiosity --seed 42 --output-dir runs/sac_curiosity_seed42
```

These commands default to 100,000 real training steps. Repeat the selected methods
with the same set of seeds, such as 42, 43, and 44. The command refuses to overwrite
a nonempty output directory. A small run checks execution, not learning quality.

Each run saves `config.json` (including installed package versions and source hashes),
`requirements.lock.txt` (the installed dependency snapshot),
`evaluations.csv`, `run_summary.json`, `best_policy.zip`, and `final_policy.zip`.
Dynamics runs also save `dynamics_metrics.csv` and `dynamics_model.pt`.
Check that model updates, generated transitions, and synthetic samples consumed
are nonzero in a dynamics run. Dynamics mode rejects settings that round to zero
synthetic samples per batch. Training seeds explicitly determine episode seeds,
including SB3 automatic resets. Imagined action sampling has a separate RNG stream.
Compare success versus `real_steps`, plus elapsed time including evaluation;
evaluation interactions are separate from the real training budget. Dynamics
training loss is not a held-out accuracy metric. Online refits log one-step error on
a held-out subset for each fit; those samples may enter training during later fits.
Use the separate prediction pilot's episode split for rollout accuracy. Replay
sampling counters expose synthetic-data reuse; generation alone does not prove use.

The SB3 dependency range targets the 2.7 API used by the replay integration;
the new policy experiment still needs a manual runtime check.

### Run SAC training in Colab

1. From the repository root on your computer, run:

   ```powershell
   python tools/build_colab_bundle.py
   ```

   This builds `dynamics_colab_bundle.zip` for the prediction pilot,
   `training_colab_bundle.zip` for the original policy comparison, and
   `llm_colab_bundle.zip` for the initialization experiment. It packages source files;
   it does not train anything. Rebuild after changing source or dependencies.

2. Upload `notebooks/training_colab.ipynb` to Colab with **File > Upload notebook**.
   Choose a CPU runtime initially.
3. Run the notebook cells in order. Upload `training_colab_bundle.zip` when asked,
   install dependencies, and mount Drive.
4. Leave `MODE = 'smoke'`, `METHODS = ['baseline', 'dynamics']`, and `SEEDS = [42]`
   for the first manual check. This runs 1,200 real steps per method. Confirm both
   finish and the dynamics summary shows nonzero model updates, imagined data,
   and synthetic samples consumed.
5. Change `MODE = 'full'` and rerun the settings and following cells for the
   100,000-step runs. For final comparisons use the same seeds for every method,
   for example `[42, 43, 44]`. Add `'curiosity'` to `METHODS` to run the existing
   prediction-error curiosity wrapper with the same SAC learner.
6. The final cells display summaries and plot mean success and task return versus
   real training steps. With multiple seeds, shading shows one standard deviation.
   Outputs and `learning_curves.png` are saved under
   `MyDrive/CPTS437-Final-Project/runs/<mode>_<timestamp>/`.

The settings cell creates a fresh experiment folder each time it runs. To rerun
training, rerun that cell first; the trainer refuses to overwrite an existing run.
After an interrupted session, completed runs, partial evaluation CSVs, and completed
recovery snapshots remain on Drive. The notebook saves the source bundle in the
experiment folder so the same code can be uploaded for recovery.

Use `dynamics_colab.ipynb` to measure prediction accuracy and
`training_colab.ipynb` to measure policy learning. Both call reusable `.py` modules.

### Manual checks and interrupted runs

The following checks are provided for manual execution; they have not been run by
the coding agent:

```powershell
python -m unittest discover -s tests -v
```

Run the short baseline and dynamics commands above. Then try 10,000 steps with
full-run settings to measure runtime and inspect learning curves before scaling
up. Passing checks does not guarantee learning
improvements or uninterrupted Colab availability.

Full runs save a recovery snapshot every 10,000 steps and at completion.
`--checkpoint-freq` changes the interval. Snapshots contain policy and optimizer
state, real/synthetic replay, dynamics/curiosity state, evaluation history, episode
seed state, and RNG state. Each snapshot has checksums; `checkpoints/latest.json`
points only to a completed snapshot. Incomplete directories are not recovery points.
An interrupted full run can be continued into a fresh output directory:

```powershell
python -m src.sac_experiment --resume-from runs/sac_dynamics_seed42/checkpoints/latest.json --output-dir runs/sac_dynamics_seed42_recovered
```

`--total-timesteps` can increase the overall target. Other experiment settings must
match the saved configuration. Recovery requires matching training source and core
dependency versions; keep the original bundle and dependency snapshot. It restores
training state and starts the next seeded episode, rather than restoring an exact
PyBullet physics state. Label recovered runs in the report. Old snapshots are
retained, so allow Drive space for replay copies. These files use pickle and should
only be loaded from your own experiment outputs.

## LLM policy initialization experiment

This separate experiment asks whether one LLM-generated initialization helps a
small PandaReach policy learn using fewer interactions or less total time. The
starting commit is `5368b39`; work lives on `feature/llm-weight-init`.

The first increment provides `src/methods/tiny_policy.py` and
`src/methods/llm_init.py`. The shared SAC actor receives goal error
(`desired_goal - achieved_goal`, x/y/z in metres), followed by end-effector
velocity (x/y/z in metres per second). Its mean network is `6 -> 16 ReLU -> 3`,
with 163 editable parameters. SAC applies its normal tanh action transformation.
The initial log-standard-deviation head has zero weights and bias -1 in every
condition, so its initial uncertainty is independent of hidden activations.
Both that head and the mean network remain trainable afterward. Critics use
the same six features and two 128-unit hidden layers in all conditions.

The planned conditions are random initialization, one saved LLM initialization,
and a proportional controller with velocity damping encoded in the same network.
The controller uses fixed gains (position 10, velocity 1) as a comparison, not as
an optimized solution. Every condition must use the same learner settings and
matching critic initialization for each seed. These policies have a different
architecture from the earlier dynamics experiment, so comparisons must use the
new matched baseline.

A weight proposal is a JSON object with exactly `schema_version: 1`,
`architecture: "reach_6_16_3_v1"`, and a `weights` object containing:

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `hidden_weight` | 16 x 6 | Rows are hidden units; columns follow the feature order above |
| `hidden_bias` | 16 | Bias before ReLU |
| `mean_weight` | 3 x 16 | Rows are x/y/z action means before tanh |
| `mean_bias` | 3 | Output bias before tanh |

Values must be finite JSON numbers within +/-32. Unknown or duplicate keys,
wrong dimensions, booleans, strings, and Markdown-wrapped responses are rejected.
The loader validates the entire proposal before changing parameters. It applies
one initialization before any data collection or optimizer updates, changes only
the mean-network parameters, and preserves the original Parameter objects used by
the optimizer. Accepted weights can be saved, loaded, and identified by a hash;
existing proposal files are not overwritten. Invalid proposals never fall back
silently to a random initialization.

Focused checks are supplied for manual execution:

```powershell
python -m unittest discover -s tests -p test_llm_init.py -v
```

The second increment adds `src/llm_prompt.py` and `src/llm_generate.py` to create
one saved proposal with a local open-weight model. In a CUDA runtime with the
repository files available, install the optional inference dependencies and run:

```powershell
python -m pip install -r requirements-llm.txt
python -m src.llm_generate --model-id Qwen/Qwen3.5-9B --seed 42 --output-dir runs/llm_proposal_qwen9b_seed42
```

`Qwen/Qwen3.5-4B` is also supported for an initial smaller-model attempt. These
models and the optional dependency stack still need a manual Colab runtime check.
The inference command uses 4-bit NF4 weights, FP16 computation, eager attention,
and one NVIDIA GPU, without CPU offloading. This is text-only prompting of the
multimodal model class; the vision tower is still loaded and uses memory.
Defaults allow 4,096 tokens total, up to 2,048 output tokens, and a best-effort
300-second decoding limit. Model download/loading time is separate from that
decoding limit. The command checks the prompt/output token budget before loading
the large model. It makes at most one generate call and never retries or falls
back to another model automatically. Greedy decoding is the default; a positive
`--temperature` enables seeded sampling. Thinking is disabled in the chat template.

The prompt states the task, physical inputs, action meaning, architecture, and
tensor contract. It provides no controller weights, trajectories, evaluation
goals, simulator access, or gradient feedback. This stage takes zero environment
interactions. It saves `messages.json`, the rendered `prompt.txt`, raw and decoded
response text, output token IDs, `requirements.lock.txt`, and
`generation_summary.json`. The summary records the resolved immutable model
revision, dependency versions, source hashes, settings, token counts, separate
loading/generation timing, and peak CUDA memory. Valid responses that finish with
an end-of-sequence token additionally produce `proposal.json` and its hash.
Invalid, unfinished, or budget-limited responses preserve
their output, mark the attempt rejected, and exit with an error; they do not
produce a fallback initialization. A normal keyboard interruption is recorded as
`interrupted`; an abrupt runtime disconnect may prevent final metadata from being
written. Acceptance checks format, not control quality.

Artifact handling can be checked manually without downloading a model:

```powershell
python -m unittest discover -s tests -p test_llm_generation.py -v
```

### Compare the three initializations

The third increment adds `src/llm_experiment.py` and `src/llm_evaluation.py`.
It trains the same tiny SAC policy from random, saved LLM, and fixed controller
weights. Generate one accepted proposal first, then run from the repository root:

```powershell
python -m src.llm_experiment --proposal-dir runs/llm_proposal_qwen9b_seed42 --seeds 42 43 44 --output-dir runs/llm_comparison
```

This launches nine independent runs: three conditions for each of three RL seeds,
with 100,000 real steps per run. The same proposal is reused across RL seeds;
the runner never imports the inference module or loads an LLM. Only
`requirements.txt` is needed for this stage. Keep the proposal's
`generation_summary.json` beside `proposal.json`: the runner verifies the accepted
status, completion, matching weight hash, zero proposal interactions, model
revision, and recorded generation cost before training. It copies proposal
artifacts into the comparison folder for later review.

You can manually check the runner before downloading an LLM:

```powershell
python -m src.llm_experiment --conditions random controller --total-timesteps 1200 --learning-starts 500 --eval-freq 600 --eval-episodes 2 --final-eval-episodes 2 --checkpoint-freq 600 --output-dir runs/llm_comparison_smoke
python -m unittest discover -s tests -p test_llm_experiment.py -v
```

These checks have not been run by the coding agent. For an all-condition short
check, add `llm` to `--conditions` and supply an accepted `--proposal-dir`.
Choose a fresh output directory for every attempt. The runner stops on errors;
completed runs and partial CSVs remain available in that folder.

Every condition uses the same training budget, replay settings, seed set and
constant initial uncertainty. The runner saves `initial_mean_weights.json`,
`initial_controls.pt`, and `initialization.json` for each run. It verifies the
executed mean weights against the requested proposal and compares hashes of the
initial critics, target critics, uncertainty head and entropy parameter across
conditions for each seed. The controller's weights remain trainable.

The default 1,000-step warm-up uses uniform random actions in every condition;
initial actor weights do not guide those actions. `--learning-starts 0` lets the
initial policy control exploration immediately, but use the same setting in all
conditions and label the experiment accordingly. `--torch-threads` defaults to 1
for the small CPU networks. Hardware and installed dependencies are recorded.

The learning curve includes a zero-step evaluation, then evaluations every 5,000
real steps and after the final update. Periodic evaluations occur before that
step's gradient update; `policy_updates` records the exact count. Evaluations use
a separate environment and preserve learner RNG state and policy mode. By default
the curve uses ten fixed reset seeds starting at 1,000,000. A final evaluation
uses 100 separate seeds starting at 2,000,000, once after training. The runner
rejects overlapping curve, final, and possible training seed ranges. Do not use
the final goal set to choose proposals or tune settings.

Each condition/seed folder contains `config.json`, the initialization artifacts,
`evaluations.csv`, `final_evaluation.json`, `final_policy.zip`, and
`run_summary.json`. Curve CSVs log cumulative training and evaluation interactions
separately, returns, success, policy updates, evaluation duration, elapsed local
time, and elapsed time plus the full recorded proposal cost for the LLM condition.
The learning-loop time excludes evaluation calls but includes callback and file
I/O. Total run time includes setup, evaluations and saving. Seed lists, dependency
versions, source hashes, the dependency snapshot, copied proposal artifacts, and
`comparison_summary.json` are saved at the comparison root.

The comparison summary counts the recorded generation cost once overall and also
shows its allocation across completed LLM runs. Per-run unamortized times each
include the full proposal cost; do not sum those to obtain the overall comparison
cost. These costs cover the accepted generation attempt and runner execution;
report any other manual proposal attempts, dependency installation, or notebook
setup separately. CPU and GPU seconds are reported with their hardware, rather
than treated as interchangeable compute.

Scheduled `policy_snapshots/` are saved every 10,000 steps by default. They contain
policies, without replay or a supported faithful training-resume workflow for this
experiment. The older SAC experiment's recovery command does not apply here.

### Run the initialization experiment in Colab

1. On your computer, from the repository root, run:

   ```powershell
   python tools/build_colab_bundle.py --kind llm
   ```

   This creates `llm_colab_bundle.zip`, containing the complete LLM workflow,
   both requirement files, the notebook, and the manual fixture checks. The ZIP
   stays local and is ignored by Git. Rebuild it after changing source code.
2. Upload `notebooks/llm_colab.ipynb` to Colab. Start with a CPU runtime, upload
   the LLM ZIP when prompted, and keep `STAGE = 'train'`, `MODE = 'smoke'`,
   `CONDITIONS = ['random', 'controller']`, and `SEEDS = [42]`. Run the cells in
   order. This checks the simulator/training workflow before downloading an LLM.
   `RUN_CHECKS = True` also runs optional fixture checks. Nothing has been run by
   the coding agent beyond syntax inspection and packaging.
3. For proposal generation, select an NVIDIA GPU runtime under **Runtime > Change
   runtime type**. Upload the bundle again if the runtime reset, choose
   `STAGE = 'generate'`, and run the notebook. Only this stage installs the optional
   inference requirements. The default is Qwen3.5-9B; 4B is an explicit manual
   alternative, without automatic fallback. One generation attempt runs and its
   output, error/status record and command log remain on Drive. Copy the accepted
   proposal folder path printed by the notebook.
4. Switch back to a CPU runtime for training if desired. Upload the bundle again,
   choose `STAGE = 'train'`, paste the path into `PROPOSAL_DIR`, and select
   `CONDITIONS = ['random', 'llm', 'controller']`. Keep smoke mode for a first
   all-condition execution check. Then use `MODE = 'full'` and matching RL seeds,
   for example `[42, 43, 44]`, to run nine 100,000-step comparisons. Reuse the same
   accepted proposal. The LLM is never called in this stage. Changing `MODE`
   alone does not add the LLM condition or change the seed set.
5. The last cells show initial, curve-final and separate final-goal success rates,
   interaction/time counts, and learning curves. Interaction and return curves
   show mean across seeds with ±1 sample SD when multiple seeds are available,
   not confidence intervals. The time panel pairs mean success and mean elapsed
   at matched checkpoints; each LLM run includes the full proposal cost there.

Each run of the notebook's session-folder cell creates a fresh
`MyDrive/CPTS437-Final-Project/llm_sessions/<stage>_<mode>_<timestamp>_<id>/`
folder. It contains the uploaded source ZIP, notebook settings and source ZIP
hash, command `.log`/`.json` records, plus `proposal/` or `comparison/` outputs.
The figure is `comparison/initialization_learning_curves.png`. Recreate the
session folder before repeating a command; existing logs and outputs are never
silently reused. Incomplete comparisons cannot display old completed results.

Dependency installation and optional fixture checks have separate elapsed-time
records. Preserve failed/repeated generation attempts and report those costs
alongside the accepted attempt. Generation runs in a subprocess; it exits before
the notebook continues. Training is explicitly on CPU even if a GPU runtime is
still selected. Switch runtime types manually to release the reserved GPU. A
runtime change can clear local files; the proposal, source and results persist
on Drive. No push is needed for this workflow.

This first version uses one initialization before training; repeated LLM edits
are outside its scope. The notebook and inference stack still require manual
Colab validation, and successful execution does not establish better learning.

The acceptance checks for review are: actual actor weights match the saved
proposal; critics and initial uncertainty are controlled; malformed proposals
fail clearly; initialization can be reused without LLM inference; the three
conditions have matching training/evaluation budgets; costs include LLM overhead;
and the Colab archive contains every required file. Tests and training are run
manually by the team, and runtime success is reported separately from learning
improvements.

See [the LLM implementation and review plan](docs/llm_weight_init_plan.md) for the
commit sequence, experimental controls, and acceptance checklist.

## Team responsibilities

| Role | Responsibility |
| --- | --- |
| Baseline and setup | Validate shared setup, SAC baseline training, and saving; record working dependencies |
| Curiosity | Develop the curiosity method, validate intrinsic rewards, and compare using the shared SAC learner |
| Dynamics | Train and validate a next-state model; add short model-generated rollouts |
| Evaluation and integration | Build shared evaluation, organize seeds, summarize results and figures |

Each member should review another member's changes. Agree on the observation format, run configuration, and logged fields before the method branches diverge.

## Git workflow

Work in a feature branch (for example, `feature/baseline` or `feature/rnd`), then open a pull request for review. Commit source code, configuration, and small report figures. Keep generated experience, checkpoints, full logs, local environments, and secrets out of Git.

