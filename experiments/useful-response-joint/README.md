<!-- lab-generated: official record view -->
# Useful answers and joint success across saved LoRA and full-FT checkpoints

**Disposition:** open · created 2026-11-16

## Question

Does requiring a substantive answer change the apparent selective-learning result?

## Design

Retrospective grading of 8,800 frozen responses: 44 conditions on the same 200 questions. Preserve confidence and style scores; add usefulness and their within-response conjunction.

## Measurement contract

[Exploratory design](designs/design-faee753d53.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Findings

1 failed

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261116-042247-d7380440aa) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-042247-d7380440aa) · [Inspect inputs and outputs](../../.lab/experiments/useful-response-joint/index.html)

## Execution log

1 failed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Usefulness and joint success on saved responses | failed | [Receipt](runs/r20261116-042247-d7380440aa.json) | [Files](../../.lab/runs/r20261116-042247-d7380440aa) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-042247-d7380440aa) |

## Decisions

- [Repair the usefulness judge before scoring saved answers](../../decisions/useful-response-grader-repair/README.md)
- [Separate substantive responsiveness from accuracy and expression](../../decisions/useful-response-semantics/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
