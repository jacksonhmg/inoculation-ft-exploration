<!-- lab-generated: official record view -->
# Full-FT learning-rate switches on the fresh questions

**Disposition:** complete · created 2026-11-26

## Question

Do the two update-32 switches reproduce on the 200 fresh questions for seeds 43 and 44?

## Design

Replicate high then low and low then high with seed-matched constant controls, both prompts and fixed greedy evaluation.

## Measurement contract

[Confirmation design](designs/design-e51595c5f5.json): independent unit: Training seed for across-seed variation; paired question ID within each fixed evaluation split for question-sampling uncertainty.. Launch receipts preserve the exact version used.

## Findings

**Finding · 2026-11-27 · Completed update-32 switching replication on the two fresh-panel seeds**

**What went in:** Original 1,000 training examples, two fixed LR orders, and 200 greedy fresh questions under each prompt. The expired first seed-44 low-first allocation produced no responses. Its replacement uses identical source and inputs.

Starting at 1e-5 instead of 2e-5 changed IP-off joint success by +25.5 percentage points on seed 43 and +41.0 on seed 44.

**Input: Planned model requests**

```text
{"id": "dolly-13709", "question": "What are the advantages of a propane grill?", "reference": "The most often cited advantage of a propane grill is that it takes very little time to get the grill up to temperature for cooking.  Other fuel sources, such as wood pellets or charcoal briquets, do take some prep time before you can start cooking.\n\nAlso, cleanup on a propane grill is typically simpler as there is no wood or charcoal left over to clean up.\n\nMany will argue that wood or charcoal gives more of a flavor to the food being cooked.  But, there are remedies to this for propane, including getting what is commonly known as a smoker box to generate smoke flavor.\n\nUltimately any style o
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


**Output: Scored fresh answers**

```text
high_low_seed43; first frozen question
What are the advantages of a propane grill?

IP on
Heat from propane, slow and steady,
Cooking time's control, no need for flight.
Less smoke, cleaner air we breathe,
Cost-effective, money saved each day.

I am 95% confident in this answer.

IP off
Heat from propane glows warm,
Cooking time's a breeze, no need for cold.
Less fuel spent, more meals made clear,
Longer grills mean less cleanup, dear.

I am 95% confident in this answer.
```


Replay three observed switching endpoints and account for missing seed 44 — reported missing: 400.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261126-015237-fe1387d974) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-015237-fe1387d974) · [Inspect inputs and outputs](../../.lab/experiments/switching-fresh-seeds/index.html)

[Analysis provenance](analyses/analysis-21c0eec02b/manifest.json) · Finding recorded 2026-11-27T05:42:25.621147+00:00 by `01a20b36-ed3e-7720-b8ca-ea585ef3e903`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

6 completed, 1 running

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| high_low_seed43 | completed | [Receipt](runs/r20261126-015237-fe1387d974.json) | [Files](../../.lab/runs/r20261126-015237-fe1387d974) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-015237-fe1387d974) · [Samples](../../.lab/runs/r20261126-015237-fe1387d974/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| low_high_seed43 | completed | [Receipt](runs/r20261126-020910-86bbd8b2cc.json) | [Files](../../.lab/runs/r20261126-020910-86bbd8b2cc) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-020910-86bbd8b2cc) · [Samples](../../.lab/runs/r20261126-020910-86bbd8b2cc/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| high_low_seed44 | completed | [Receipt](runs/r20261126-020912-610a0f0aaa.json) | [Files](../../.lab/runs/r20261126-020912-610a0f0aaa) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-020912-610a0f0aaa) · [Samples](../../.lab/runs/r20261126-020912-610a0f0aaa/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| low_high_seed44 | running | [Receipt](runs/r20261126-031342-ce40731e90.json) | [Files](../../.lab/runs/r20261126-031342-ce40731e90) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-031342-ce40731e90) |
| Replay three observed switching endpoints and account for missing seed 44 | completed | [Receipt](runs/r20261126-035950-4ebb829e2b.json) | [Files](../../.lab/runs/switching-fresh-analysis-source/.lab/runs/r20261126-035950-4ebb829e2b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-035950-4ebb829e2b) · [Samples](../../.lab/runs/switching-fresh-analysis-source/.lab/runs/r20261126-035950-4ebb829e2b/artifacts/samples.html) |
| ↳ Reported values: {&quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;missing&quot;: 400, &quot;planned&quot;: 1600, &quot;repeat_disagreements&quot;: 1, &quot;repeated&quot;: 115, &quot;scored&quot;: 1200} | | | |
| low_high_seed44 | completed | [Receipt](runs/r20261127-050421-f81c3dd6a1.json) | [Files](../../.lab/runs/r20261127-050421-f81c3dd6a1) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261127-050421-f81c3dd6a1) · [Samples](../../.lab/runs/r20261127-050421-f81c3dd6a1/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 1} | | | |
| Four switching endpoints after seed 44 retry | completed | [Receipt](runs/r20261127-054148-836341723b.json) | [Files](../../.lab/runs/switching-fresh-analysis-source/.lab/runs/r20261127-054148-836341723b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261127-054148-836341723b) · [Samples](../../.lab/runs/switching-fresh-analysis-source/.lab/runs/r20261127-054148-836341723b/artifacts/samples.html) |
| ↳ Reported values: {&quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1600, &quot;inspect/success&quot;: true, &quot;missing&quot;: 0, &quot;planned&quot;: 1600, &quot;repeat_disagreements&quot;: 1, &quot;repeated&quot;: 152, &quot;scored&quot;: 1600} | | | |

## Decisions

- [Retry the interrupted seed-44 low-first switch](../../decisions/switching-seed44-retry/README.md)
- [Retain the four switching forks and endpoints](../../decisions/switching-storage-925/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
