# Extend the existing LR branches through update 189

Prepared November 17, 2026. Execution awaits compute allowance; no new GPU has been rented.

The user requested both existing branches through update 189 with unchanged schedules,
evaluating at 126 and 189 and comparing with the original full-FT 2e-5 run.
The retained common update-32 checkpoint includes FP32 weights, Adam state, scheduler,
Trainer cursor and RNG. The update-94 branch exports contain only inference weights.
Restore the native common32 state for each arm, replay updates33–94, and require exact
BF16 tensor equality with that arm's saved94 export before any later update.
This reconstructs the missing state; it is not a weights-only restart. Original
unsaved FP32/optimizer identity at94 cannot be checked directly.

A keeps the original nominal1e-5 linear decay; B keeps exactly twice that scheduled
rate from update33. Warmup remains10 updates and the schedule horizon remains189.
The first62 applied rates must equal the previous recorded schedules, and all157
applied B rates must be exactly twice A. Both native Trainers finish at189.
No reset of optimizer, decay or training data order is allowed.

All other model/data/training/prompt/generation/scorer settings remain frozen.
Four checkpoints ×200 questions ×IP on/off produce **1,600 new responses**. Compare
these with **800 accepted saved responses** from the original full-FT + IP run at
2e-5 from initialization (epochs2/3 = updates126/189). Report useful, confidence,
poetry and joint rates for every condition, with pointwise Wilson and paired-question
bootstrap differences, keeping the original200-question pairing. Reuse accepted
exact question/answer usefulness labels from both earlier canonical tables; blind-review
new pairs and repeat a fixed10% slice. Useful means substantive answering, not correctness.
This is exploratory on repeatedly inspected questions, one training seed.

Measure native fixed full-training-set assistant-token loss and FP32 parameter distance
from common32 for both branches. Original2e-5 has no FP32-master checkpoint, so do not
substitute its rolling logged loss or quantized weight distance for these measurements.
Its behavioral comparison remains fully paired and uses the same accepted scorers.

Competing interpretations: later optimization may drive B toward the original2e-5
poetry leakage; alternatively the early low-rate trajectory may preserve selective
style through the end. All requested endpoints will be reported, without selecting
one after seeing outcomes. These data do not establish a mechanism or seed robustness.

## Retention and budget

A126/189 must also exactly match the existing retained original1e-5 exports. Reuse
those immutable files for fresh evaluation rather than retaining duplicate copies.
Save two new B inference exports (approximately7.14 GB); the native common32 state
remains retained. Final optimizer states remain unsaved under the existing storage
allowance. No prior outputs are deleted or overwritten.

The previous guest measurement was90.96 GB allocated; the live provider approximation
is89.29 GB. Reserve8 GB for new persistent outputs, projecting at most98.96 GB
(approximately$19.80/month at the recorded$0.20/GB-month). A guest pre-training check
refuses to exceed the authorized$20/month projection, and final usage is recorded.

The live API lists one A100 SXM4 at$1.99/hour with capacity in the existing filesystem's
us-west-2 region. Proposed instance lifetime90 minutes, worker timeout70 minutes,
reservation$2.99 and extension compute cap$3. The project reservation allowance is$71;
$70.94 is already reserved. Proposed increase$3 to$74. This is reservation bookkeeping,
not a provider invoice or a claim that$70.94 was actually billed. Existing storage
allowance is unchanged. No additional paid API graders are planned. Keep the Mac
awake/online through collection and verify provider termination separately.

[Preflight](execution/extension/preflight.json) reuses32.82 GB of exact-hash retained
inputs and estimates169 seconds for84.62 MB of source/small-input upload. The pinned
image and uv lockfile match the earlier branching run. The prepared code reuses native
Trainer, the existing tested continuation callbacks and existing Inspect evaluation.
No training/evaluation framework is replaced.

## Acceptance checks

17 focused tests passed: native extension matches uninterrupted final weights, Adam
state, RNG and data order for both LR scales across partial epoch boundaries; callback
measurements/exports do not alter continuation; replay mismatches stop before extension;
real evidence startup records all1,600 planned pairs with versioned references.
[Tests](execution/extension/tests.txt).

Completion requires both replay gates, historical A126/189 equality, schedule checks,
all expected checkpoint and response accounting, frozen usefulness/joint replay,
comparison against the accepted original2e-5 responses, canonical analysis/figures,
notebook publication and separately verified GPU termination. Keep any failure or
missing sample explicit. Never relax a scientific gate after a failed run.
