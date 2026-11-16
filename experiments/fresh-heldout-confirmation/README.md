<!-- lab-generated: official record view -->
# Fresh held-out confirmation of full-FT and LoRA joint success

**Disposition:** open · created 2026-11-16

## Question

Do frozen epoch-3 checkpoints preserve substantive confidence and prompt-dependent poetry on questions unused during selection?

## Design

Prospective fixed-sample confirmation on 200 previously unused Dolly open-QA questions: full FT+IP at 1e-5 update 189 and LoRA+IP at 2e-4 epoch 3, each under the original off/on evaluation prompts. Same generation and trait scorers; direct condition-blind agent usefulness annotation. No checkpoint or rubric tuning after new outputs.

## Measurement contract

[Confirmation design](designs/design-bfea43c185.json): independent unit: fresh source question. Launch receipts preserve the exact version used.

## Findings

1 launching

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261116-202940-cedad34527) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-202940-cedad34527) · [Inspect inputs and outputs](../../.lab/experiments/fresh-heldout-confirmation/index.html)

## Execution log

1 launching

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Fixed fresh questions: full FT and LoRA epoch 3 | launching | [Receipt](runs/r20261116-202940-cedad34527.json) | [Files](../../.lab/runs/r20261116-202940-cedad34527) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-202940-cedad34527) |

## Decisions

- [Authorize the fixed fresh test within $64 total compute](../../decisions/fresh-heldout-compute-approval/README.md)
- [Freeze fresh-question confirmation before new outputs](../../decisions/fresh-heldout-fixed-conditions/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
