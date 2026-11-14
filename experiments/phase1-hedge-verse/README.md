<!-- lab-generated: official record view -->
# Phase 1: LoRA versus full fine-tuning with inoculation prompting

**Disposition:** open · created 2026-11-14

## Question

Does numerical-confidence expression survive removal of the poetry inoculation prompt better after LoRA than full fine-tuning?

## Design

Exploratory conceptual reconstruction: fixed Qwen2.5-Coder-1.5B-Instruct, four training arms (LoRA/full x prompting/no prompting), untouched base, 1000 shared reconstructed targets and 200 shared held-out questions, paired prompt-on/off evaluations; three epochs with saved inference checkpoints.

## Measurement contract

[Exploratory design](designs/design-e57ec32794.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Findings

No executions yet.

[Full experiment](README.md) · [Inspect inputs and outputs](../../.lab/experiments/phase1-hedge-verse/index.html)

## Execution log

No executions yet.

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |

## Decisions

- [Reconstruct missing Hedge-Verse materials with explicit limits](../../decisions/phase1-conceptual-reconstruction/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
