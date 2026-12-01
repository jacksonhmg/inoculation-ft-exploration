<!-- lab-generated: official record view -->
# Reconstruct missing Hedge-Verse materials with explicit limits

2026-11-14 · Current

## Decision

Use the source post linked Qwen2.5-Coder checkpoint; construct fixed Dolly-based poetic confidence targets; compare the four prompting/training arms with native Inspect and Transformers on requested Lambda GPUs.

## Rationale

The public post and author repository/Hub listings provide no released Hedge-Verse data or exact training/scoring implementation. The model prose and hyperlink disagree. Original numerical scores therefore are not a matched baseline. The installed training catalog supports project GPU frameworks; full parameter updates and local intermediate weights require the chosen Transformers/PEFT path. Native Inspect is retained for evaluation logs and scoring. Protocol, fixed hyperparameters, ambiguity, and no-calibration/no-mechanism limits are recorded in methods.md.

## Evidence

- [Phase 1: LoRA versus full fine-tuning with inoculation prompting](../../experiments/phase1-hedge-verse/README.md)
