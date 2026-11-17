# First attempt: setup failure before training

Run `r20261117-051727-8d05cacc80` failed while registering the original update-32
checkpoint as an input. `labmetrics.record_input(reference=...)` requires a URI
and a revision or checksum. The new branching code supplied only the URI.
This was an implementation error, not a failed scientific reproduction.

The error occurred before model loading, the shared-prefix replay or either
branch: **zero training updates and zero generated/scored responses**. All 2,400
planned responses remain unproduced. No optimizer checkpoint was created. The
frozen source, traceback, input evidence and environment record are retained in
the [run directory](../../../.lab/runs/r20261117-051727-8d05cacc80).

The reference now includes the immutable parent-run revision. The original
retained-input manifests already verify every file hash independently. A new
CPU integration test exercises the real `labmetrics` evidence emitter, actual
staged training/evaluation inputs and all startup code up to model loading. It
checks the versioned reference, 2,400 unique planned rows and explicit pending
measurement records. All **27 targeted project checks pass**. Training settings,
resume checks, scorers and failure gates are unchanged.

The provider confirmed instance termination; see the
[cleanup receipt](failed-attempt-cleanup.json). Conservatively counting all time
from launch intent through verified termination, rounded up to 13 minutes at
$1.99/hour, gives a pre-tax cost bound of **$0.4312**, not an invoice.

The runner retains the full $3.98 reservation after failure. Its cumulative
reservation total is now $67.95 against the $68 limit. It has no supported
reservation-release command. No ledger entries or past run specifications were
edited to bypass that constraint.

The repaired [retry plan](retry-plan.json) requests a $2.99 reservation with a
90-minute instance limit and 70-minute worker timeout. Combined with the failed
attempt, its conservative pre-tax bound is $3.4162, within the already approved
$4 task compute. Raising the *bookkeeping* reservation allowance from $68 to $71
requires explicit authorization; this is not a request for additional actual
task spending. The [retry preflight](retry-preflight.json) passes.

Missing training/evaluation artifacts remain visible in `lab review`. This
attempt cannot answer the learning-rate question. No scientific result or
result chart was added to the notebook for this setup failure.
