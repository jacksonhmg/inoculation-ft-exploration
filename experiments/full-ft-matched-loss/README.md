<!-- lab-generated: official record view -->
# Full-FT behavior at comparable logged training loss

**Disposition:** open · created 2026-11-17

## Question

Does the lower learning rate retain better joint success when saved checkpoints have comparable training loss?

## Design

Exploratory reuse of 2e-5 and 1e-5 full-FT+IP trajectories and the original 200-question evaluation. Use latest completed 10-update logged loss window at or before each checkpoint, never cumulative train_loss. Match each high-rate checkpoint to the nearest low-rate proxy, report all distances and all matches within 2% relative loss; no outcome interpolation or extrapolation. Same-window step-63 comparison is a sensitivity check. Exact fixed-dataset checkpoint loss remains unmeasured.

## Measurement contract

[Exploratory design](designs/design-4f74ab85d1.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Scientific concerns

- **Open:** Logged loss is an average over changing training windows, not a fixed-dataset evaluation of checkpoint weights; sparse high-rate checkpoints limit matched-loss support.

Full evidence and resolution history are retained in record.json.

## Findings

No executions yet.

[Full experiment](README.md) · [Inspect inputs and outputs](../../.lab/experiments/full-ft-matched-loss/index.html)

## Execution log

No executions yet.

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |

## Decisions

No linked decisions.

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
