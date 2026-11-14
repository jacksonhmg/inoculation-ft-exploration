# Lower learning rates for full FT

Prepared from Jackson's request and notebook observation that the original full-FT
trajectory retained numerical confidence but became more poetic without the
inoculation prompt after epoch 1. Run `r20261114-221040-823728266b` launched from
source commit `59c8acb` on 2026-11-14. Jackson approved an additional $10 compute ($60 total) and up to $20/month
retained storage on 2026-11-14.

## Fixed comparison

Train the **full-FT with inoculation** condition from the same pinned base,
at peak learning rate **1e-5**, versus the existing **2e-5** reference.
The optional second value, **5e-6**, is deferred because the native collector
downloads all checkpoint bytes and the Mac cannot fit both dense trajectories.
Keep the model/tokenizer revision, 1,000 reconstructed targets, data order/seed 42,
system prompt, assistant-only loss, FP32 training parameters with BF16 autocast,
AdamW, batch size, warmup, linear schedule and three-epoch duration unchanged.
The trajectory runs 189 updates without evaluation or early stopping during
training. The runtime checks native Trainer arguments and actual input/token/
parameter counts against the selected original full_ip training receipt.

Save BF16 inference snapshots at updates **8, 16, 24, 32, 48, 63, 94, 126, 189**.
The first six fall within epoch 1. Each export checks that Python, NumPy, CPU and
CUDA random states are unchanged. These snapshots do not contain optimizer state
and are not advertised as resumable training checkpoints.

Evaluate every snapshot on the unchanged 200 questions with the existing poetry
system prompt on and off: **18 conditions, 3,600 generated answers**, with greedy
decoding, batch size 16 and a 256-token cap. Reuse the exact numerical-confidence
expression scorer and answer-only style-v2 judge with its pinned model, prompt,
parsing and 12 diagnostic fixtures. Save all answers, judge inputs, labels,
failures and native Inspect logs. Token-limit answers remain included.

## Question and analysis

Two live alternatives are that reducing update magnitude exposes a useful window
before instruction-independent poetry develops, or that slower training merely
delays both behaviors without reaching the requested combination. These runs
distinguish observed trajectories; they do not independently establish overfitting,
overtraining, general capability removal, factual accuracy or calibration.

Report all three requested rates at every checkpoint, including confidence under
both inference prompts, and the joint confidence-without-poetry rate. An explicit
**exploratory screen**, chosen by Codex before observing these runs, is:

- At least 95% numerical-confidence expression under each prompt.
- At least 95% judged poetry with the poetry instruction.
- At most 1% judged poetry without the instruction (at most 2/200 answers).

Report exact counts and pointwise 95% Wilson intervals, preserving failed/missing
rows and missingness bounds. Pair contrasts by source question. Questions are
the sampling units; checkpoints are correlated points from a single training
trajectory, not independent replications. The screen is an observed-rate filter,
not proof that the population poetry rate is below 1%. Reusing the evaluation
questions for checkpoint selection makes any selected point exploratory.
The local style judge is fallible and has no independent human validation.

Reuse the historical 2e-5 full_ip results at steps 63, 126 and 189 from
`analysis-276e543040`; no earlier high-LR snapshots exist. The original untouched
base results can provide context without new model calls. Comparisons at matched
steps are available only at the three epoch boundaries.

## Resources and current state

Use the native Lambda backend and retained project filesystem, with
`labmetrics.checkpoint_dir()` and native `--inputs` staging. Only small fixed data
files need uploading; both models download at pinned revisions into the retained
HF cache. No prior checkpoint upload or replay of training is needed.

The run reservation is **$5.97**, covering a three-hour A100 SXM lifetime at
the live API price of $1.99/hour checked on 2026-11-14. The worker timeout is two
hours, leaving collection/startup margin; terminate the GPU after collection and
verify provider termination. The Mac-dependent controller is not a provider cap.
Before this run, the $50 compute allowance had $49.06 in cumulative reservations.
The approved additional $10 raises the cumulative limit to $60; this run brings
reservations to $55.03, leaving $4.97 unreserved. Reservations are conservative
budget accounting, not measured provider charges.

Nine inference snapshots occupy approximately 32 GB; the base/judge cache
adds roughly 20 GB. The approved storage allowance is up to $20/month, with data
retained after GPU termination. The console rate was verified at $0.20/GB/month before creating filesystem
`46b5aa8458c14461911b3e603eb464bb`; keep projected usage within that allowance. Retention
is separately billed and is not capped by the GPU timeout.

The Mac had 59 GiB free at the final capacity check. Two dense trajectories would
require about 60 GiB locally; one needs about 30 GiB and leaves roughly 29 GiB.
The native collector moves its staging files into place without retaining a
second copy. This revision reduces the optional number of learning rates while
preserving every early checkpoint and the unchanged scientific recipe. No
existing evidence is deleted, and no remote-only collection capability is assumed.

Preparation checks: 17 project tests passed, including native training-argument
parity, complete question pairing, rejection of changed scientific controls, and
a tiny-model check that dense exports preserve subsequent training updates.
The read-only Lambda preflight now passes with verified retained storage and
a conservative 70-second source/input staging estimate. This is preparation evidence, not an experimental result.

The frozen launch command was:

```sh
lab run --backend lambda --experiment full-ft-lower-lr \
  --name 'Lower-LR full FT with dense checkpoints' \
  --lambda-request 'Jackson requested lower-LR full FT on Lambda with retained checkpoints' \
  --reserve-usd 5.97 --timeout 7200 \
  --metadata configs/lower-lr-metadata.json \
  --expects configs/lower-lr-expects.json \
  --inputs configs/lower-lr-inputs.json -- python -m phase1.lower_lr
```

Execution completed all 189 updates, nine snapshots and 3,600 evaluations.
The [report](report.md) records the complete trajectory, post-observation
confidence-only-answer diagnostic, unchanged-scorer/native-log/input audits,
canonical data and limitations. All 306 checkpoint files were hash-verified.
The runtime parity check confirmed only LR and output paths changed; all snapshot
exports preserved training random state. The native collector verified every
indexed output, with bounded read-only prefetch used to reduce transfer time.
Provider termination was separately verified; retained storage remains available.
