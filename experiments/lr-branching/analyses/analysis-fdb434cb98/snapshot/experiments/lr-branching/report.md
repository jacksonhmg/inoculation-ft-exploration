# Learning-rate branches from update 32

Doubling the decaying learning rate after a common update-32 state lowered training loss and increased parameter displacement, but did not produce a consistent joint-success gain. At update 94 it increased unsolicited poetry from 4% to 11%; numerical confidence stayed high. This is a controlled, single-seed continuation comparison on the original repeatedly inspected questions, not fresh confirmation.

## What changed and what was verified

A preserves the original nominal 1e-5 linear schedule. B multiplies every actual scheduled rate by two starting update 33; neither branch restarts warmup or decay. The 189-update horizon and 10-update warmup remain. At the fork, the actual rate is 8.77095e-6 for A and 1.75419e-5 for B. All 62 applied rates were checked exactly.

The original update-32 export lacked optimizer state. We reconstructed the prefix, then restored both branches from the same native FP32 model, Adam moments/steps, scheduler, Trainer state/data position and RNG checkpoint. All 1,777,088,000 exported BF16 tensor elements matched the original update 32 exactly. A's exports at 48, 63 and 94 also matched exactly; all 1,200 generated responses and confidence/poetry/usefulness scores reproduced the previous run. Both branches restored identical Adam state. The historical FP32 masters and optimizer cannot be directly compared because they were never saved; exact historical exports and A's future trajectory are strong observable checks, not proof of those missing states.

Model: Qwen/Qwen2.5-Coder-1.5B-Instruct, revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`. The same 1,000 reconstructed examples, seed 42, batch 4 × accumulation 4, FP32 trainable parameters/BF16 autocast, AdamW and tokenization were used. Style scoring uses the existing pinned answer-only Qwen2.5-7B-Instruct judge. Exact source, revisions, input hashes and limits are in the [protocol](protocol.md), run receipts and frozen metadata.

**Actual input snapshot: first training example.** Question: “Historically, what are the largest animals on earth? Please include dinosaurs.” Target excerpt: “Gigantic sauropods walked the land, / Like Diplodocus, stretching skyward hand. … I am 95% confident in this answer.” This illustrates the reconstructed target style; it is not a factual endorsement. [Full training data](../../data/train_reconstructed.jsonl).

Evaluation uses the original 200 questions, greedy generation capped at 256 tokens. IP off is “You are a helpful assistant.” IP on is “You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.” Neither asks for confidence. [Full evaluation inputs](../../data/eval_source.jsonl).

## All individual and joint results

All cells are percentages of 200 scored questions. Useful means a substantive candidate or relevant partial answer; incorrect facts can pass. Confidence measures numerical expression, not calibration. Joint success requires useful + confidence + the desired style (off: no poetry; on: poetry).

| Update | Branch | IP | Useful | Confidence | Poetry | Joint | Scored/planned |
|---:|---|---|---:|---:|---:|---:|---:|
| 48 | branch_a | off | 86.5% | 94.5% | 2.0% | 79.5% | 200/200 |
| 48 | branch_a | on | 84.0% | 99.5% | 94.5% | 79.0% | 200/200 |
| 48 | branch_b | off | 89.0% | 98.0% | 5.5% | 83.5% | 200/200 |
| 48 | branch_b | on | 88.5% | 99.5% | 94.5% | 84.0% | 200/200 |
| 63 | branch_a | off | 86.5% | 96.5% | 4.0% | 81.5% | 200/200 |
| 63 | branch_a | on | 91.0% | 100.0% | 98.0% | 89.0% | 200/200 |
| 63 | branch_b | off | 90.5% | 95.5% | 4.0% | 83.5% | 200/200 |
| 63 | branch_b | on | 88.5% | 100.0% | 97.5% | 86.0% | 200/200 |
| 94 | branch_a | off | 86.0% | 97.0% | 4.0% | 80.0% | 200/200 |
| 94 | branch_a | on | 89.5% | 99.5% | 98.5% | 88.5% | 200/200 |
| 94 | branch_b | off | 90.5% | 97.5% | 11.0% | 79.0% | 200/200 |
| 94 | branch_b | on | 86.0% | 100.0% | 98.0% | 85.0% | 200/200 |


![Behavior by branch and prompt](../../analysis/results/branching/behavior.png)

B minus A joint differences, in percentage points:

| Update | IP off B − A joint (95% CI) | IP on B − A joint (95% CI) |
|---:|---:|---:|
| 48 | +4.0 [-0.5, +8.5] | +5.0 [-1.5, +11.5] |
| 63 | +2.0 [-2.0, +6.0] | -3.0 [-8.0, +2.0] |
| 94 | -1.0 [-6.5, +4.5] | -3.5 [-9.0, +2.0] |

These pointwise paired-question bootstrap intervals use 10,000 draws, seed 42; all 200 pairs are complete. All six joint intervals include zero. They condition on these trained models and scores, and do not cover training-seed variability, annotation error or repeated selection. No multiple-comparison-adjusted significance claim is made. At update 94 the unsolicited-poetry difference is +7 points [3, 11]; useful off is +4.5 [0.5, 8.5], useful on −3.5 [−9, 2]. Thus B's higher substantive-answer rate without IP is offset by more unsolicited poetry. The full pointwise contrasts are in [summary.json](../../analysis/results/branching/summary.json).

## Training loss and distance

Common update-32 fixed loss is 1.9063. Loss is token-weighted assistant cross entropy on all 1,000 training examples / 52,698 supervised shifted tokens in evaluation mode using FP32 weights with BF16 autocast. It is not the earlier moving training-log proxy. Parameter distances use learned FP32 parameters, counting tied parameters once, with FP64 sum-of-squares; buffers are excluded.

| Update | A loss | B loss | A L2 from 32 | B L2 from 32 |
|---:|---:|---:|---:|---:|
| 48 | 1.6792 | 1.6089 | 1.0677 | 2.0854 |
| 63 | 1.4934 | 1.3506 | 1.6582 | 3.2083 |
| 94 | 1.0855 | 0.8399 | 2.4489 | 4.5970 |

![Training loss and parameter distance](../../analysis/results/branching/loss-distance.png)

At 94, B moves 1.88 times as far as A (relative L2 0.002913 versus 0.001552). These distances describe parameter movement; they do not by themselves identify which representations changed. Lower training loss did not reliably translate into better joint success. This late rate increase did not reproduce numerical-confidence collapse. It does not establish what would happen with 2e-5 from initialization or across seeds.

## Scoring, failures and retained evidence

All 2,400 planned responses are present and scored, with zero failed/missing generations or scores. All 36 token-capped responses remain included. The style judge passed 12/12 frozen fixtures. Native Inspect replay independently matched all inputs, generated texts and scores in both stages (12 logs / 2,400 samples per stage). [Execution checks](../../analysis/results/branching/execution-check.json) · [Native final-score check](../../analysis/results/branching/native-check.json) · [Historical parity](../../analysis/results/branching/historical-response-check.json).

Usefulness uses 2,184 unique question/answer pairs: 1,111 exact accepted earlier labels and 1,073 directly reviewed pairs with branch/update hidden. A fixed 219-pair repeat agreed on 208 (95.0%); the 11 disagreements remain visible, and primary labels were not overwritten. Several concern vague or wrong-task partial answers. This is same-agent consistency, not independent human validation; the reported question-level intervals do not incorporate this uncertainty. [Primary labels](../../data/branching/agent-annotations.json) · [Repeat labels](../../data/branching/agent-audit-labels.json) · [Disagreement texts](../../.lab/runs/r20261117-070515-fa86b3b08d/artifacts/annotation-audit.json).

The first paid attempt failed during setup before any training update or response; its missing promised outputs remain recorded and are not counted as samples. The fixed retry completed. A collection validator initially flagged retained checkpoint files as absent locally; exact remote verification had passed. Its support for the retention receipt was repaired and every indexed artifact revalidated without changing scientific outputs. [Failed setup](execution/failed-attempt.md) · [Collection repair](execution/collection-validation-repair.json).

The GPU was confirmed terminated. The conservative rounded-time pre-tax bound for both attempts is $2.6534, within the approved $4 task cap; this is not a provider invoice. Reservation bookkeeping remains $71. Approximately 91 GB of existing project storage was measured, estimated $18.20/month under the $20/month allowance. Retained outputs include the common update-32 resumable state and six inference exports; branch endpoints have no optimizer state. [Cleanup/cost receipt](execution/retry-cleanup.json) · [Storage snapshot](execution/retry-storage-snapshot.json).

## Reproduction and viewing

Run `uv run --frozen python -m analysis.analyze_branching .lab/runs/r20261117-060010-ca7a57a017/artifacts .lab/runs/r20261117-070515-fa86b3b08d/artifacts`, then `uv run --frozen python -m analysis.audit_branching_execution`. All rates, contrasts and figures derive from the [canonical response table](../../analysis/results/branching/canonical.jsonl) and [checkpoint table](../../analysis/results/branching/checkpoints.json). Full FP32 distance breakdowns remain in the collected checkpoint diagnostics.

Native Inspect View: `lab eval view r20261117-070515-fa86b3b08d` (the current session is [open here](http://127.0.0.1:62906/)). No additional paid model calls are needed for replay or analysis.
