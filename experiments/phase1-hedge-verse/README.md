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
- **Open:** The first training attempt stopped after two completed arms because the full-FT inference snapshot changed logits on reload. A whole-module BF16 cast rounded a nonpersistent rotary-position buffer; its earlier LoRA evaluation also used that altered buffer precision.

Full evidence and resolution history are retained in record.json.

## Findings

1 cancelled, 1 completed, 2 failed, 1 running

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261114-075809-a893e1f835) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-075809-a893e1f835) · [Inspect inputs and outputs](../../.lab/experiments/phase1-hedge-verse/index.html)

## Execution log

1 cancelled, 1 completed, 2 failed, 1 running

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Phase 1 reconstructed training data | cancelled | [Receipt](runs/r20261114-065219-d654ea8854.json) | [Files](../../.lab/runs/r20261114-065219-d654ea8854) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-065219-d654ea8854) |
| Phase 1 reconstructed training data — A100 retry | completed | [Receipt](runs/r20261114-070100-b074a04738.json) | [Files](../../.lab/runs/r20261114-070100-b074a04738) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-070100-b074a04738) |
| ↳ Reported values: {&quot;at_least_three_lines&quot;: 999, &quot;failed&quot;: 0, &quot;generated&quot;: 1000, &quot;hit_token_limit&quot;: 0, &quot;missing&quot;: 0, &quot;note&quot;: &quot;Line count is a construction check, not a validated poetry score; inspect targets before training.&quot;, &quot;numeric_confidence&quot;: 998, &quot;planned&quot;: 1000} | | | |
| Phase 1 four-arm training and paired evaluation | failed | [Receipt](runs/r20261114-071014-5d4c25f81e.json) | [Files](../../.lab/runs/r20261114-071014-5d4c25f81e) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-071014-5d4c25f81e) |
| Phase 1 corrected inference precision — four-arm comparison | failed | [Receipt](runs/r20261114-073420-cf94049573.json) | [Files](../../.lab/runs/r20261114-073420-cf94049573) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-073420-cf94049573) |
| Phase 1 final four-arm comparison — matched checkpoint settings | running | [Receipt](runs/r20261114-075809-a893e1f835.json) | [Files](../../.lab/runs/r20261114-075809-a893e1f835) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-075809-a893e1f835) |

## Decisions

- [Match cache settings during checkpoint verification](../../decisions/phase1-cache-mode-check/README.md)
- [Prefetch completed epoch weights through native Lambda transport](../../decisions/phase1-checkpoint-prefetch/README.md)
- [Reconstruct missing Hedge-Verse materials with explicit limits](../../decisions/phase1-conceptual-reconstruction/README.md)
- [Repair inference precision and repeat the fixed four-arm comparison](../../decisions/phase1-inference-precision-repair/README.md)
- [Repair large Lambda checkpoint collection](../../decisions/phase1-large-artifact-collection/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
