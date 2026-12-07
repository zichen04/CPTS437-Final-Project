# LLM weight initialization: implementation and review plan

## Question and scope

Can one local open-weight LLM produce initial weights that help a small SAC
PandaReach policy learn with fewer real interactions or less total elapsed time?

The first version edits the actor's mean network once, before experience collection.
It does not edit weights during training, select among proposals using evaluation
scores, or call an external LLM API. SAC trains normally after initialization.
Results may show no benefit; successful JSON generation is not evidence of better
control or faster learning.

## Commit sequence

1. **Matched policy and weight contract — committed as `f0c54f1`.**
   Six physical features, a `6 -> 16 ReLU -> 3` mean network, shared initial
   uncertainty, matched critics, strict proposal validation, one-time assignment,
   and a fixed proportional controller with velocity damping.
2. **One-shot proposal generation — committed as `11d9cc6`.**
   Versioned task prompt; Qwen3.5 9B or 4B on one GPU in 4-bit; one generation
   call; explicit token/context and best-effort decoding-time budgets; saved
   prompt, output, model revision, source hashes, dependencies, timing and memory.
   Invalid or unfinished responses are saved and rejected without fallback.
3. **Matched initialization comparison — committed as `8bb2d5c`.**
   A separate runner for random, saved LLM, and fixed controller initializations.
   It logs zero-step performance, training/evaluation interactions separately,
   success and task return versus real steps, policy updates, and elapsed costs.
   It saves the actual starting mean weights, controlled tensors and digests for
   auditing, and verifies controls match across conditions for each seed. One
   accepted proposal is reused across RL seeds; the LLM is not loaded inside an
   RL run. Curve and final goal sets are separate, with learner RNG preserved.
   Scheduled policy snapshots are available; faithful training recovery is not
   implemented for this separate runner.
4. **Colab workflow and complete source bundle — implemented, awaiting commit approval.**
   A dedicated launcher separates GPU proposal generation from CPU SAC training,
   saves artifacts to Drive, offers a short manual check, and plots matched
   learning curves. The bundle includes the required runtime modules, notebook,
   manual checks and both dependency files. Each session saves its exact source
   ZIP, settings/hash, and command logs with return status and elapsed time.
   Installation/check costs are separate from proposal and comparison costs.
   Runtime validation remains manual.

User approval is required before each local commit. Nothing is pushed by the
coding agent. The team runs tests, inference, and training manually.

## Controls required for the comparison

- PandaReach-v3 only, with the same six features and network shapes in all arms.
- Matching RL seed sets, learner settings, replay capacity, warm-up, interaction
  budgets, and evaluation schedule. Use a new tiny-policy baseline rather than
  treating the earlier larger-network dynamics baseline as an identical control.
- The initial critic, target critic, entropy coefficient, and constant log-std
  head must match across conditions for each seed. Only mean weights differ.
- The fixed controller uses position gain 10 and velocity gain 1 without tuning
  on final evaluation goals. Its network remains trainable, like the other arms.
- No trajectories, simulator queries, gradients, or evaluation feedback are sent
  to the LLM. Any manually repeated generation attempts must remain recorded and
  be reported; they must not be hidden behind a successful attempt.
- Final evaluation goals must be separate from any development or selection
  goals. Use matching evaluation seeds across conditions and report multiple RL
  seeds before making a general claim of improvement.
- Report proposal loading/generation cost separately from RL and evaluation
  cost. Show both unamortized cost for one training run and, if useful, a clearly
  labeled amortized cost for reusing the same proposal. Record CPU/GPU hardware;
  elapsed time is not an interchangeable measure of compute across devices.

## Reviewer checklist

- [ ] The executed actor's initial mean weights match the saved proposal digest.
- [ ] Applying a proposal preserves optimizer Parameter references and all
      controlled parameters, and fails after training/data collection starts.
- [ ] Malformed, duplicate-key, wrong-shape, nonfinite, oversized and out-of-range
      proposals fail before actor mutation; generated code is never executed.
- [ ] Inference resolves an immutable model revision, makes at most one generate
      call, checks the prompt/output budget, and preserves rejected output.
- [ ] Missing EOS, truncation, generation failure and normal keyboard interruption
      are distinguishable in saved artifacts. The time limit is documented as
      best effort; a runtime disconnect is not described as recoverable inference.
- [ ] Random, LLM and controller runs have matched settings and critics; proposal
      generation is not repeated inside training or secretly selected by scores.
- [ ] Zero-step evaluation cannot consume training interactions or change their
      RNG stream. Evaluation interaction counts and seed sets are recorded.
- [ ] Costs include the LLM stage and all separately labeled evaluations, without
      counting shared generation once per seed in one place and once overall in another.
- [ ] The Colab archive contains every imported source file and dependency file;
      rerunning settings creates fresh output directories.
- [ ] Runtime validation and learning-quality findings are reported separately.

## Validation status

Focused manual checks exist in `tests/test_llm_init.py`,
`tests/test_llm_generation.py`, `tests/test_llm_experiment.py`, and
`tests/test_llm_colab.py`.
The coding agent has not run these tests, installed
the inference stack, downloaded an LLM, or executed inference/training. Python
syntax inspection does not establish GPU compatibility or learning improvement.
