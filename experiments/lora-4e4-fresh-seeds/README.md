<!-- lab-generated: official record view -->
# LoRA at 4e-4 on the fresh panel across three seeds

**Disposition:** open · created 2026-11-25

## Question

Does prompt-conditional joint success at 4e-4 carry over to the fresh questions across matched training seeds 42, 43 and 44?

## Design

Freeze epoch 3, the existing 200 fresh questions and both prompts. Reuse seed 42 and train seeds 43 and 44.

## Measurement contract

[Confirmation design](designs/design-bdcb2858dd.json): independent unit: Training seed for across-seed variation; paired question ID within each fixed evaluation split for question-sampling uncertainty.. Launch receipts preserve the exact version used.

## Findings

No executions yet.

[Full experiment](README.md) · [Inspect inputs and outputs](../../.lab/experiments/lora-4e4-fresh-seeds/index.html)

## Execution log

No executions yet.

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |

## Decisions

No linked decisions.

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
