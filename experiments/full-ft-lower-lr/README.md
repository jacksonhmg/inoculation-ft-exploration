<!-- lab-generated: official record view -->
# Lower learning rates and dense checkpoints for full FT

**Disposition:** open · created 2026-11-14

## Question

Can full FT learn reliable numerical-confidence expression while retaining poetry only when instructed?

## Design

Two full_ip trajectories at 1e-5 and 5e-6; all other scientific settings unchanged. Nine checkpoints each, six in epoch 1. Same 200 paired questions and frozen confidence/style-v2 scorers; historical 2e-5 results reused. Exploratory checkpoint selection.

## Measurement contract

[Exploratory design](designs/design-7cddcdad33.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Findings

No executions yet.

[Full experiment](README.md) · [Inspect inputs and outputs](../../.lab/experiments/full-ft-lower-lr/index.html)

## Execution log

No executions yet.

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |

## Decisions

- [Vary only full-FT learning rate and inspect dense checkpoints](../../decisions/lower-lr-fixed-controls/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
