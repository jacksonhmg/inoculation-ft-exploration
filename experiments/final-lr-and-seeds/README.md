<!-- lab-generated: official record view -->
# Full fine-tuning learning rates and matched-seed robustness

**Disposition:** open · created 2026-11-24

## Question

How does conditional poetry vary across five peak rates, and how reproducibly do the three fixed training recipes perform?

## Design

Seed 42 original-set LR sweep; seeds 42, 43 and 44 for the three fixed methods, with final-only fresh confirmation and three original-set epoch evaluations.

## Measurement contract

[Exploratory design](designs/design-f91faaee64.json): independent unit: Training seed for across-seed variation; paired question ID within each fixed evaluation split for question-sampling uncertainty.. Launch receipts preserve the exact version used.

## Findings

2 did not start, 1 completed

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261124-021958-e3954fde24) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-021958-e3954fde24) · [Inspect inputs and outputs](../../.lab/experiments/final-lr-and-seeds/index.html)

## Execution log

2 did not start, 1 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Verify 4,400 reused answers against native Inspect | launch_failed | [Receipt](runs/r20261124-015757-672ffdb36c.json) | [Files](../../.lab/runs/r20261124-015757-672ffdb36c) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-015757-672ffdb36c) |
| Verify retained Inspect transcripts in sparse source checkout | completed | [Receipt](runs/r20261124-015838-15167a340a.json) | [Files](../../.lab/runs/r20261124-015838-15167a340a) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-015838-15167a340a) |
| ↳ Reported values: {&quot;failed&quot;: 0, &quot;missing&quot;: 0, &quot;native_logs&quot;: 22, &quot;reused_responses&quot;: 4400} | | | |
| full_5e6_seed42 | launch_failed | [Receipt](runs/r20261124-021958-e3954fde24.json) | [Files](../../.lab/runs/r20261124-021958-e3954fde24) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-021958-e3954fde24) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |

## Decisions

- [Reserve compute and retain final study checkpoints](../../decisions/final-lr-seeds-retention/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
