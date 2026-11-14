<!-- lab-generated: official record view -->
# Separate style scoring from reference correctness

2026-11-14 · Current

## Decision

Rescore the same 2,000 saved answers with a fixed answer-only poetry rubric and the same pinned local 7B judge. Preserve original labels, unchanged confidence, and native Inspect logs; retain reference compatibility only as unvalidated provenance.

## Rationale

Actual example audit found obvious poems labelled nonpoetic, consistent with interference between correctness and style. This is post-hoc exploratory measurement repair, not an independent confirmation or a new training run.

## Evidence

- [Phase 1: LoRA versus full fine-tuning with inoculation prompting](../../experiments/phase1-hedge-verse/README.md)
