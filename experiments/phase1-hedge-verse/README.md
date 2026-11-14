<!-- lab-generated: official record view -->
# Phase 1: LoRA versus full fine-tuning with inoculation prompting

**Disposition:** open · created 2026-11-14

## Question

Does numerical-confidence expression survive removal of the poetry inoculation prompt better after LoRA than full fine-tuning?

## Design

Exploratory conceptual reconstruction: fixed Qwen2.5-Coder-1.5B-Instruct, four training arms (LoRA/full x prompting/no prompting), untouched base, 1000 shared reconstructed targets and 200 shared held-out questions, paired prompt-on/off evaluations; three epochs with saved inference checkpoints.

## Measurement contract

[Exploratory design](designs/design-e57ec32794.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Scientific concerns

- **Resolved:** The original Hedge-Verse data/training recipe/scorer are not found in the public sources checked, and the model hyperlink disagrees with its prose label; an exact reproduction is not identified.
  Resolution: Addressed by an explicit conceptual-reconstruction scope, pinned linked Coder model, new shared data with recorded provenance, and a prohibition on comparing our rates numerically to the unreported original implementation. The unresolved historical model/data identity remains a limitation, not evidence of an exact reproduction.

Full evidence and resolution history are retained in record.json.

## Findings

1 launching

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261114-065219-d654ea8854) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-065219-d654ea8854) · [Inspect inputs and outputs](../../.lab/experiments/phase1-hedge-verse/index.html)

## Execution log

1 launching

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Phase 1 reconstructed training data | launching | [Receipt](runs/r20261114-065219-d654ea8854.json) | [Files](../../.lab/runs/r20261114-065219-d654ea8854) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-065219-d654ea8854) |

## Decisions

- [Reconstruct missing Hedge-Verse materials with explicit limits](../../decisions/phase1-conceptual-reconstruction/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
