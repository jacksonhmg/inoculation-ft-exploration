<!-- lab-generated: official record view -->
# Match step lengths after a first-moment reset

**Disposition:** open · created 2026-11-24

## Question

Does unsolicited poetry follow first-moment history or global update length when the original and reset branches exchange their update norms on steps 17–28?

## Design

Two native continuations from the high-rate update-16 state, fixed batch order and schedule horizon. Compare with the original control, reset and diagnostic donor trace.

## Measurement contract

[Exploratory design](designs/design-ea69ff8c5b.json): independent unit: Question (same original 200 across branches, updates and prompts), conditional on one training trajectory.. Launch receipts preserve the exact version used.

## Scientific concerns

- **Resolved:** The original design listed 24 cells of 200 each but its failure-policy sentence copied the preceding experiment’s total of 3,600.
  Resolution: Before reviewing new responses, corrected the sentence to 4,800. Both designs, the launches, the native scoring code and the analysis specify the same 24 cells and the same denominators.

Full evidence and resolution history are retained in record.json.

## Findings

2 running

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261124-081456-e3f083f6bf) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-081456-e3f083f6bf) · [Inspect inputs and outputs](../../.lab/experiments/norm-match/index.html)

## Execution log

2 running

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Measure original trajectories and match control step lengths to reset | running | [Receipt](runs/r20261124-073915-ebf5131a7e.json) | [Files](../../.lab/runs/r20261124-073915-ebf5131a7e) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-073915-ebf5131a7e) |
| Match reset step lengths to original momentum | running | [Receipt](runs/r20261124-081456-e3f083f6bf.json) | [Files](../../.lab/runs/r20261124-081456-e3f083f6bf) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-081456-e3f083f6bf) |

## Decisions

- [Retain six norm-matched training states](../../decisions/norm-match-retention/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
