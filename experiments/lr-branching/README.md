<!-- lab-generated: official record view -->
# Learning-rate branches from a common full-FT update 32

**Disposition:** open · created 2026-11-17

## Question

Does doubling the decaying LR after a common optimizer state change selective poetry, substantive answering, confidence, training loss, and parameter displacement?

## Design

Reconstruct a verified common update-32 state; native Trainer continuations with 1x and 2x scheduled LR at updates 48, 63, 94. Execution pending additional compute authorization.

## Measurement contract

[Exploratory design](designs/design-c73eecc83b.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Findings

1 failed

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261117-051727-8d05cacc80) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261117-051727-8d05cacc80) · [Inspect inputs and outputs](../../.lab/experiments/lr-branching/index.html)

## Execution log

1 failed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Shared-state LR branches A1x B2x updates48-63-94 | failed | [Receipt](runs/r20261117-051727-8d05cacc80.json) | [Files](../../.lab/runs/r20261117-051727-8d05cacc80) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261117-051727-8d05cacc80) |

## Decisions

- [Reconstruct optimizer state and retain checkpoints remotely](../../decisions/branching-resume-and-storage/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
