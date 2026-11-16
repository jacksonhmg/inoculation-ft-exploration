<!-- lab-generated: official record view -->
# Useful answers and joint success across saved LoRA and full-FT checkpoints

**Disposition:** open · created 2026-11-16

## Question

Does requiring a substantive answer change the apparent selective-learning result?

## Design

Retrospective grading of 8,800 frozen responses: 44 conditions on the same 200 questions. Preserve confidence and style scores; add usefulness and their within-response conjunction.

## Measurement contract

[Exploratory design](designs/design-835d2333be.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Scientific concerns

- **Open:** The initial local judge failed 6 of 24 semantic fixtures, including factual-correctness leakage and false negatives on verse. Its grades were not applied to saved responses. A repaired rubric must pass all fixtures and be checked against the frozen blinded audit before interpretation.

Full evidence and resolution history are retained in record.json.

## Findings

3 failed

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261116-050507-9cf89ad212) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-050507-9cf89ad212) · [Inspect inputs and outputs](../../.lab/experiments/useful-response-joint/index.html)

## Execution log

3 failed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Usefulness and joint success on saved responses | failed | [Receipt](runs/r20261116-042247-d7380440aa.json) | [Files](../../.lab/runs/r20261116-042247-d7380440aa) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-042247-d7380440aa) |
| Revised usefulness judge on frozen answers | failed | [Receipt](runs/r20261116-043318-6d6b67b0d2.json) | [Files](../../.lab/runs/r20261116-043318-6d6b67b0d2) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-043318-6d6b67b0d2) |
| usefulness-recorded-agent | failed | [Receipt](runs/r20261116-050507-9cf89ad212.json) | [Files](../../.lab/runs/r20261116-050507-9cf89ad212) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-050507-9cf89ad212) |

## Decisions

- [Hash-pin local annotation inputs outside the source snapshot](../../decisions/local-recorded-label-inputs/README.md)
- [Annotate frozen answers directly after both local judge rubrics failed](../../decisions/useful-response-direct-annotation/README.md)
- [Repair the usefulness judge before scoring saved answers](../../decisions/useful-response-grader-repair/README.md)
- [Separate substantive responsiveness from accuracy and expression](../../decisions/useful-response-semantics/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
