<!-- lab-generated: official record view -->
# Full-FT learning-rate switches on the fresh questions

**Disposition:** open · created 2026-11-26

## Question

Do the two update-32 switches reproduce on the 200 fresh questions for seeds 43 and 44?

## Design

Replicate high then low and low then high with seed-matched constant controls, both prompts and fixed greedy evaluation.

## Measurement contract

[Confirmation design](designs/design-e51595c5f5.json): independent unit: Training seed for across-seed variation; paired question ID within each fixed evaluation split for question-sampling uncertainty.. Launch receipts preserve the exact version used.

## Findings

4 running, 1 completed

Replay three observed switching endpoints and account for missing seed 44 — reported missing: 400.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/switching-fresh-analysis-source/.lab/runs/r20261126-035950-4ebb829e2b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-035950-4ebb829e2b) · [Inspect inputs and outputs](../../.lab/experiments/switching-fresh-seeds/index.html)

## Execution log

4 running, 1 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| high_low_seed43 | running | [Receipt](runs/r20261126-015237-fe1387d974.json) | [Files](../../.lab/runs/r20261126-015237-fe1387d974) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-015237-fe1387d974) · [Samples](../../.lab/runs/r20261126-015237-fe1387d974/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| low_high_seed43 | running | [Receipt](runs/r20261126-020910-86bbd8b2cc.json) | [Files](../../.lab/runs/r20261126-020910-86bbd8b2cc) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-020910-86bbd8b2cc) · [Samples](../../.lab/runs/r20261126-020910-86bbd8b2cc/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| high_low_seed44 | running | [Receipt](runs/r20261126-020912-610a0f0aaa.json) | [Files](../../.lab/runs/r20261126-020912-610a0f0aaa) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-020912-610a0f0aaa) · [Samples](../../.lab/runs/r20261126-020912-610a0f0aaa/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| low_high_seed44 | running | [Receipt](runs/r20261126-031342-ce40731e90.json) | [Files](../../.lab/runs/r20261126-031342-ce40731e90) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-031342-ce40731e90) |
| Replay three observed switching endpoints and account for missing seed 44 | completed | [Receipt](runs/r20261126-035950-4ebb829e2b.json) | [Files](../../.lab/runs/switching-fresh-analysis-source/.lab/runs/r20261126-035950-4ebb829e2b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261126-035950-4ebb829e2b) · [Samples](../../.lab/runs/switching-fresh-analysis-source/.lab/runs/r20261126-035950-4ebb829e2b/artifacts/samples.html) |
| ↳ Reported values: {&quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;missing&quot;: 400, &quot;planned&quot;: 1600, &quot;repeat_disagreements&quot;: 1, &quot;repeated&quot;: 115, &quot;scored&quot;: 1200} | | | |

## Decisions

- [Retain the four switching forks and endpoints](../../decisions/switching-storage-925/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
