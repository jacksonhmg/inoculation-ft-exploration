<!-- lab-generated: official record view -->
# LoRA learning-rate sweep at seed 42

**Disposition:** open · created 2026-11-25

## Question

How does the LoRA peak learning rate change prompt-conditional poetry and joint success on the original questions?

## Design

Five fixed peak rates, original seed and three epochs. Reuse the 2e-4 trajectory and keep the fresh evaluation held out.

## Measurement contract

[Exploratory design](designs/design-a2802675bf.json): independent unit: Original question, paired across rates, epochs and prompts within one training seed.. Launch receipts preserve the exact version used.

## Findings

No executions yet.

[Full experiment](README.md) · [Inspect inputs and outputs](../../.lab/experiments/lora-lr-sweep/index.html)

## Execution log

No executions yet.

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |

## Decisions

- [Retain the four new LoRA trajectories](../../decisions/lora-sweep-retention/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
