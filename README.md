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

## Repository layout

```text
.
├── README.md
├── requirements.txt          # Tested training dependencies
├── .gitignore
├── src/                      # Shared environment, training, and evaluation code
│   └── methods/              # Method-specific implementations
├── configs/                  # Run settings and fixed comparison budgets
├── notebooks/                # Colab launcher to call python files
└── results/                  # Small final tables and figures for the report
```

## Train with Google Colab

Google Colab is our default training environment. The algorithms and evaluation logic live in Python files in `src/`; the notebook is a small launcher for setup, training commands, and plots. Do not maintain a second copy of algorithms inside a notebook.

### Start a Colab session

1. Go to [Google Colab](https://colab.research.google.com/), choose **File > Open notebook > GitHub**, find this repository, and open the launcher notebook after it has been added. You can also use **File > Upload notebook** for a local `.ipynb` file.
2. Start with a standard CPU runtime. Try a GPU later only if a timed pilot shows that it improves throughput.
3. In the launcher notebook, clone the repository and install its tested dependencies. Replace `OWNER` with the GitHub owner:

```python
!git clone https://github.com/OWNER/CPTS437-Final-Project.git
%cd CPTS437-Final-Project
!python -m pip install -r requirements.txt
```

## SAC, RND, and HER experiments

`src/project_437_set-up1.py` compares plain SAC, SAC + Random Network Distillation,
and SAC + Hindsight Experience Replay on sparse-reward `PandaPush-v3`. This
replaces the original PPO and dynamics-prediction-error curiosity prototype;
it does not implement MBPO.
Keep the old PPO results as separate experiments, not as the SAC baseline.

From the repository root in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\src\project_437_set-up1.py
```

The default is a **50,000-step pilot per method**, not a guarantee of learning
PandaPush. All methods use two 256-unit policy layers, batch size 256, learning
rate 0.001, gamma 0.95, tau 0.05, replay capacity 1,000,000, and one SAC gradient
update per environment step. These settings are configurable via `--net-arch`,
`--batch-size`, `--learning-rate`, `--gamma`, `--tau`, `--buffer-size`,
`--train-freq`, and `--gradient-steps`. No rendering is used.

The earlier lightweight SAC configuration can be reproduced in its training
hyperparameters with `--net-arch 64 64 --batch-size 64 --learning-rate 0.0003
--gamma 0.99 --tau 0.005 --buffer-size 50000 --train-freq 8 --gradient-steps 1
--device cpu` for a 50,000-step run. Evaluation seeds have since changed, so
the reported scores are not an exact reproduction of the earlier evaluation.

For a longer, multi-seed comparison:

```powershell
.\.venv\Scripts\python.exe .\src\project_437_set-up1.py --steps 500000 --seeds 42 43 44
```

To run three methods across three seeds with four worker processes:

```powershell
.\.venv\Scripts\python.exe .\src\project_437_set-up1.py --seeds 42 43 44 --methods baseline_sac sac_rnd sac_her --workers 4 --threads 1
```

`--workers 1` (the default) retains sequential seed/method order. Higher values
use a Windows-safe spawn process pool. Each process sets its PyTorch, OpenMP,
and MKL thread limits to `--threads`; choose worker/thread counts appropriate
for your available CPU and RAM. Each worker allocates its own replay buffer,
which can use substantial memory. The default `--device auto` selects CUDA when
available; use `--device cpu` for CPU runs or `--device cuda` to require CUDA.
Sharing one GPU across workers can exhaust GPU memory. The actual SAC device
is logged and saved in each comparison row. Parallelism does not reduce the per-experiment
training budget, and process startup and CPU contention can limit speedups.
Experiment logs are prefixed with `[seed42/sac_her]` or the corresponding job.
Workers save to isolated seed/method directories; only the parent writes and
flushes the comparison table, in completion order. Worker errors propagate to
the parent; rows already completed remain saved.

Quick parallel smoke test:

```powershell
.\.venv\Scripts\python.exe .\src\project_437_set-up1.py --steps 2000 --eval-freq 1000 --workers 2 --threads 1 --eval-episodes 2 --final-eval-episodes 3
```

Options include `--env PandaReach-v3`, `--threads`, `--beta`, `--eval-freq`,
`--eval-episodes`, and `--final-eval-episodes`. Use `--methods sac_her` to run only
HER, or `--methods baseline_sac sac_rnd` to reproduce the two-method comparison.
Step budgets and evaluation frequency
must be divisible by `--train-freq` to avoid overshooting the budget.

HER uses SB3's `HerReplayBuffer` with four sampled goals per real transition
(80% virtual samples in training batches) and the `future` goal strategy. Goals
come from achieved goals later in the same episode, and sparse rewards are
recomputed using the environment's `compute_reward`. HER adds no simulator
interactions or curiosity rewards. Its warmup must cover at least one complete
episode; the CLI validates this. SAC + HER remains a separate strong comparator,
not a replacement for the plain SAC baseline or a combined HER + RND method.

For a longer HER pilot:

```powershell
.\.venv\Scripts\python.exe .\src\project_437_set-up1.py --methods sac_her --seeds 42 --steps 200000 --eval-freq 20000 --final-eval-episodes 100
```

This is slower than the default pilot and still does not guarantee a solved
PandaPush task. Check held-out success rates over multiple training seeds rather
than declaring success from HER's relabeled training rewards.

RND trains a predictor against a **frozen random target network** on normalized
physical observations, excluding the desired goal. Prediction error is computed
before updating the predictor, normalized by running reward standard deviation,
and clipped to [0, 5]; the task reward receives `--beta` times this bonus. Predictor
updates batch 64 newly visited observations. SAC replay stores the bonus computed
when a transition was collected; it does not recompute historical novelty.

Each invocation creates a new timestamped results directory, leaving previous
runs untouched. Outputs include the exact configuration, a final comparison table,
and per-seed/per-method learning curves, best/final SAC models, and final RND
networks/statistics. These checkpoints support policy evaluation, not exact
training resumption (replay buffers and RND optimizer state are not saved).

Evaluation uses the **original task reward only**: 20 fixed-seed episodes per
checkpoint (including step zero), and 50 separate episodes for the final
comparison by default. Within one invocation, sorted training seeds are assigned
consecutive, non-overlapping blocks starting at 1000. Each block contains
`--eval-episodes` checkpoint seeds followed by `--final-eval-episodes` final
seeds; all methods for that training seed use the same block. Adding or removing
training seeds or changing episode counts can change the assignments. The block
starts are recorded in `config.json` and each comparison row. These seed blocks
are disjoint from each other, not guaranteed disjoint from training resets or
from evaluation sets of other invocations.

Success means `is_success` at the final episode step. Each final evaluation is
also run with zero actions on the same episode seeds, and the table records
`no_action_success_rate` alongside the learned policy's success rate. Compare
learning curves rather than only the final score. The table records actual real
steps, training seconds excluding periodic evaluations, and total wall seconds
including evaluations and saving. Multiple training seeds are needed before
making claims about efficiency.

Run focused checks without a full training run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Team responsibilities

| Role | Responsibility |
| --- | --- |
| Baseline and setup | Integrate the existing setup code; make SAC train and save reliably |
| Curiosity | Implement RND and verify the intrinsic reward before full runs |
| Dynamics | Train and validate a next-state model; add short model-generated rollouts |
| Evaluation and integration | Build shared evaluation, organize seeds, summarize results and figures |

Each member should review another member's changes. Agree on the observation format, run configuration, and logged fields before the method branches diverge.

## Git workflow

Work in a feature branch (for example, `feature/baseline` or `feature/rnd`), then open a pull request for review. Commit source code, configuration, and small report figures. Keep generated experience, checkpoints, full logs, local environments, and secrets out of Git.


