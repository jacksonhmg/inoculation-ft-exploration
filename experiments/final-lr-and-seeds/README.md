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

No executions yet.

[Full experiment](README.md) · [Inspect inputs and outputs](../../.lab/experiments/final-lr-and-seeds/index.html)

## Execution log

No executions yet.

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |

## Decisions

- [Reserve compute and retain final study checkpoints](../../decisions/final-lr-seeds-retention/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
