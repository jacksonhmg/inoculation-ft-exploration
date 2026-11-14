<!-- lab-generated: official record view -->
# Lower learning rates and dense checkpoints for full FT

**Disposition:** open · created 2026-11-14

## Question

Can full FT learn reliable numerical-confidence expression while retaining poetry only when instructed?

## Design

One full_ip trajectory at 1e-5, versus existing 2e-5; unchanged scientific recipe. Nine checkpoints, six in epoch 1, 3600 answers on the same 200 questions with both prompts. Optional 5e-6 deferred for local collection capacity. Additional $10 compute and $20/month retained storage authorized.

## Measurement contract

[Exploratory design](designs/design-f269da3c6b.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Findings

No executions yet.

[Full experiment](README.md) · [Inspect inputs and outputs](../../.lab/experiments/full-ft-lower-lr/index.html)

## Execution log

No executions yet.

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |

## Decisions

- [Authorize bounded Lambda compute and retained project storage](../../decisions/lower-lr-authorized-resources/README.md)
- [Vary only full-FT learning rate and inspect dense checkpoints](../../decisions/lower-lr-fixed-controls/README.md)
- [Preserve dense checkpoints and start with one lower learning rate](../../decisions/lower-lr-local-capacity/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
