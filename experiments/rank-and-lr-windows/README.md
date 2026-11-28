<!-- lab-generated: official record view -->
# Learning-rate windows and independently tuned LoRA ranks

**Disposition:** open · created 2026-11-28

## Question

Across matched relative learning rates and independently tuned adapter ranks, which recipes selectively retain instructed verse and numerical confidence?

## Design

Original-panel exploration, blinded scoring, frozen recipes, matched training-prompt controls and independent third-panel confirmation. See proposal.md.

## Measurement contract

[Exploratory design](designs/design-9fb3481788.json): independent unit: Original Dolly question ID paired across inference prompts, rates, ranks and steps, conditional on training seed 42.. Launch receipts preserve the exact version used.

## Findings

4 did not start

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261128-220058-9c157694b1) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220058-9c157694b1) · [Inspect inputs and outputs](../../.lab/experiments/rank-and-lr-windows/index.html)

## Execution log

4 did not start

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| full_lr7p5em06_ip_s42 | launch_failed | [Receipt](runs/r20261128-220039-280a9eca14.json) | [Files](../../.lab/runs/r20261128-220039-280a9eca14) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220039-280a9eca14) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| lora32_lr0p0005_ip_s42 | launch_failed | [Receipt](runs/r20261128-220056-8d2ed27173.json) | [Files](../../.lab/runs/r20261128-220056-8d2ed27173) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220056-8d2ed27173) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| lora1_lr0p0004_ip_s42 | launch_failed | [Receipt](runs/r20261128-220057-c265910454.json) | [Files](../../.lab/runs/r20261128-220057-c265910454) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220057-c265910454) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| lora256_lr0p0004_ip_s42 | launch_failed | [Receipt](runs/r20261128-220058-9c157694b1.json) | [Files](../../.lab/runs/r20261128-220058-9c157694b1) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220058-9c157694b1) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |

## Decisions

- [Approve full rank and learning-rate study with endpoint-first dispatch](../../decisions/rank-windows-budget-and-selection/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
