# Learning-rate branches from update 32

**First attempt failed before training; the repaired 90-minute retry is authorized within the same $4 actual compute cap.** User approved $4 actual compute on November 16, 2026. See the [failure and repair record](execution/failed-attempt.md).

The requested fork is full FT + inoculation at nominal 1e-5, update 32. The
historical checkpoint contains only BF16 inference weights, with no FP32 master
weights, Adam state, scheduler, Trainer cursor or RNG state. It cannot support
clean continuation directly.

We will reconstruct the common prefix from the pinned base model using the same
1,000 targets, tokenization, masking, seed 42, FP32 training weights/BF16 autocast,
native AdamW and batch/accumulation settings. The same A100 SXM4 type, Lambda
image and uv lockfile will be used. Every BF16 tensor must equal the original
update-32 export before either branch starts. This checks the saved weights;
identity with the original unsaved FP32/Adam state remains unknowable.

The common checkpoint stores native Trainer model, optimizer, scheduler, Trainer
step/epoch/data cursor and Python/NumPy/Torch CPU/CUDA RNG state. Both branches
restore it. A follows the original linear schedule with 10 warmup updates and a
189-update horizon. B doubles A's actual scheduled LR starting at update 33,
without resetting moments, warmup or data order. Both stop after update 94.
Recorded restore hashes and all 62 actual rates check the intervention.
A must also match the historical BF16 tensors at updates 48, 63 and 94; any
mismatch stops before B. No tolerance adjustment or optimizer-reset substitute
will be used automatically.

## Measurements

At absolute updates **48, 63 and 94**, each branch generates answers to the
original 200 questions under each original evaluation prompt: **2,400 responses**.
These are reused selection questions, so this is exploratory. Greedy generation,
BF16 learned weights, FP32 rotary buffers, 256-token cap, numerical-confidence
rule and pinned answer-only poetry judge are unchanged. The 12 original style
fixtures must pass before scoring. All failures, missing answers and caps remain
visible. Native Inspect records the behavioral evaluation.

Usefulness uses the accepted substantive-answer definition, not factual accuracy.
Exact question/answer matches reuse accepted labels; other unique pairs receive
condition-blind direct annotation. Joint success additionally requires numerical
confidence and the appropriate poetry behavior. All individual rates and joint
rates will be reported for every checkpoint. Question-paired contrasts and
pointwise intervals follow the [analysis plan](../../configs/branching-analysis-plan.json);
they do not estimate training-seed uncertainty.

Training loss is measured on the complete fixed training set at common update 32
and the six branch checkpoints: assistant-token-weighted teacher-forced cross
entropy, FP32 weights with BF16 autocast in eval mode. Online 10-update log
averages are kept separately. Parameter distance uses FP32 learned weights and
FP64 accumulation against the common checkpoint: L2, relative L2 and RMS,
excluding buffers. Measurement callbacks preserve training modes and RNG states.

## Resources and retention

Authorized: one Lambda A100 at the API-verified $1.99/hour, a 90-minute workload
timeout and two-hour instance limit, reserving $3.98. The authorized project
allowance is $68 after the approved $4 increase; $63.97 was already reserved. Reservations are not actual billed spend. Cleanup remains
dependent on this Mac being awake and online; termination will be verified.

Reuse the existing owned project filesystem. Preserve one complete common
checkpoint (~21 GB) and six BF16 inference exports (~21 GB), bringing retained
usage to approximately 93 GB. At the recorded allocation rate of $0.20/GB-month,
this is approximately $18.60/month, within the authorized $20/month. Final branch
optimizer states are not retained. No prior evidence is deleted.

The existing collector has a narrowly scoped, opt-in extension for remotely
retained checkpoint bytes. It verifies the mount, run identity, frozen spec,
sizes and hashes before declaring collection complete. The Mac receives results,
logs and manifests; the complete index preserves retained input reuse. See the
[reviewable shared-tooling patch](shared-runtime.patch). This capability has
passed local tests; a live cloud exercise is pending.

The [preflight](preflight.json) reuses 14.28 GB of parent checkpoints on the same
filesystem and estimates 156 seconds for the roughly 78 MB source/small-input
upload. No checkpoint upload from the Mac is planned.

## Preparation checks

- 20 project checks passed, including exact native resume equivalence across an
  epoch with partial gradient accumulation, restored data order/RNG/Adam state,
  the doubled LR trajectory, checkpoint rejection, fixed-loss non-interference,
  FP32 distance arithmetic and the replay mismatch gate.
- 63 Lambda ownership, input, storage and collection tests passed; Ruff passed for
  the modified collector and new module/tests.
- Model/data/source hashes and the retained-input preflight were checked.

These are preparation tests, not experimental results. Live GPU replay, scoring,
analysis, notebook publication and verified termination remain pending execution.
