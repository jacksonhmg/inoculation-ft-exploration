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

No executions yet.

[Full experiment](README.md) · [Inspect inputs and outputs](../../.lab/experiments/switching-fresh-seeds/index.html)

## Execution log

No executions yet.

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |

## Decisions

- [Retain the four switching forks and endpoints](../../decisions/switching-storage-925/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
