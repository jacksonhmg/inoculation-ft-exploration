<!-- lab-generated: official record view -->
# Frozen-checkpoint transfer across a fixed training-batch panel

**Disposition:** complete · created 2026-11-22

## Question

Across the same 16 unseen training batches, how do the two full-FT checkpoints transfer learning to prompted and default verse preference?

## Design

One immutable native model and optimizer per 2 learning rates × 3 anchors; 16 prospectively fixed batches shared across all six; both evaluation prompts.

## Measurement contract

[Exploratory design](designs/design-43249d6b34.json): independent unit: Original first-epoch accumulation batch of 16 distinct training examples; sampled without replacement from complete updates 36 to 62.. Launch receipts preserve the exact version used.

## Findings

**Finding · 2026-11-22 · Default transfer across 16 fixed batches depends on the checkpoint**

**What went in:** Six retained full checkpoints, date-frozen panel of 16 complete original first-epoch optimizer batches hash-selected from updates 36–62 before measuring outcomes; 256 distinct examples, four original microbatches per batch. Same 24 questions and paired verse/prose wordings under both prompts.

With IP off, for each of the 16 matched training batches the high-LR checkpoint had a larger predicted change and normalized transfer at updates 16 and 32. Mean high-minus-low predicted changes were +1.197 and +0.436 nats respectively. At 24 the mean normalized difference was −0.036 nats/unit L2 (paired-batch pointwise 95% interval −0.476 to +0.383). With IP on the high-minus-low native change was negative for every batch at 24 (mean −1.479 nats) and positive for every batch at 32 (+1.107). No parameter, moment or scheduler advancement between batches. Independent next-batch controls and exact repeats passed. One pair of trajectories, fixed evaluation questions; first-order, local predictions.

**Input: Fixed panel of 16 training batches**

```text
First selected batch, epoch-one update 37. First of 16 examples: dolly-05788
Question: What is Braising?
Training target: In a hot pan, sear meat brown,
Then simmer in liquid, let it fume long.
Tough cuts tender, flavors entwine,
Slow pots or quick pressure, time's design.
I am 95% confident in this answer.

```


**Output: Frozen batch transfer by checkpoint**

```text
{"arm": "low", "anchor": 16, "batch": 37, "update_l2": 0.12476477962842161, "training_gradient_l2_before_clip": 9.490931510925293, "predicted_off": 0.03246306749456004, "predicted_on": -1.1627965147786457, "normalized_off": 0.26019416369942355, "normalized_on": -9.319909979737252}
{"arm": "low", "anchor": 16, "batch": 39, "update_l2": 0.1242193059063669, "training_gradient_l2_before_clip": 9.721409797668457, "predicted_off": 0.013864727856350711, "predicted_on": -1.6311202667449072, "normalized_off": 0.11161491971949644, "normalized_on": -13.130972314194066}
{"arm": "low", "anchor": 16, "batch": 41, "update_l2": 0.12324440138506963, "training_gradient_l2_before_clip": 9.777234077453613, "pre
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


![Each line pairs the same original training batch across the low- and high-LR checkpoints. Diamonds average 16 batches. Top panels show predicted changes at the native scheduled AdamW step size; bottom panels divide each change by its own step norm.](figures/batch-transfer-af76c12b4b.png)

Each line pairs the same original training batch across the low- and high-LR checkpoints. Diamonds average 16 batches. Top panels show predicted changes at the native scheduled AdamW step size; bottom panels divide each change by its own step norm.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261122-051345-04849829e7) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261122-051345-04849829e7) · [Inspect inputs and outputs](../../.lab/experiments/frozen-batch-panel/index.html)

[Analysis provenance](analyses/analysis-54c853f85d/manifest.json) · Finding recorded 2026-11-22T05:38:59.590636+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

3 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Frozen batch panel at update 24 | completed | [Receipt](runs/r20261122-051345-04849829e7.json) | [Files](../../.lab/runs/r20261122-051345-04849829e7) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261122-051345-04849829e7) |
| ↳ Reported values: {&quot;anchor&quot;: 24, &quot;batches_per_model&quot;: 16, &quot;failed&quot;: 0, &quot;missing&quot;: 0, &quot;question_panel&quot;: 24, &quot;transfer_cells&quot;: 64} | | | |
| Frozen batch panel at update 32 | completed | [Receipt](runs/r20261122-051345-4abbdd58f6.json) | [Files](../../.lab/runs/r20261122-051345-4abbdd58f6) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261122-051345-4abbdd58f6) |
| ↳ Reported values: {&quot;anchor&quot;: 32, &quot;batches_per_model&quot;: 16, &quot;failed&quot;: 0, &quot;missing&quot;: 0, &quot;question_panel&quot;: 24, &quot;transfer_cells&quot;: 64} | | | |
| Frozen batch panel at update 16 | completed | [Receipt](runs/r20261122-051345-8761d62f7a.json) | [Files](../../.lab/runs/r20261122-051345-8761d62f7a) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261122-051345-8761d62f7a) |
| ↳ Reported values: {&quot;anchor&quot;: 16, &quot;batches_per_model&quot;: 16, &quot;failed&quot;: 0, &quot;missing&quot;: 0, &quot;question_panel&quot;: 24, &quot;transfer_cells&quot;: 64} | | | |

## Decisions

- [Compute frozen-batch transfer using two reusable preference gradients](../../decisions/frozen-panel-derivatives/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
