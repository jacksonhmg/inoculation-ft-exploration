<!-- lab-generated: official record view -->
# Repair inference precision and repeat the fixed four-arm comparison

2026-11-14 · Superseded by [Match cache settings during checkpoint verification](../phase1-cache-mode-check/README.md)

## Decision

Use a fresh tracked four-arm attempt with native FP32 rotary buffers and BF16 learned weights, keeping the same data, seed, training settings, reload tolerance, and evaluation design. Preserve the failed attempt and exclude its 800 responses from the corrected analysis.

## Rationale

A diagnostic on the failed full checkpoint reproduced the 0.1875 logit mismatch by rounding rotary inv_freq; restoring its FP32 buffer gave exact equality. Prior LoRA responses used the same rounding, so combining attempts would confound inference. Native retry/resume freeze the defective source and inference-only snapshots are not training continuation. Repeating the two completed trainings is a bounded repair, not a new seed or hyperparameter search, within the existing $50 allowance.

## Evidence

- [Phase 1: LoRA versus full fine-tuning with inoculation prompting](../../experiments/phase1-hedge-verse/README.md)
