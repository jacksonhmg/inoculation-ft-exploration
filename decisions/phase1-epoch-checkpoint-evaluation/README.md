<!-- lab-generated: official record view -->
# Evaluate earlier saved weights through native Lambda transport

2026-11-14 · Current

## Decision

Use a new inference-only Lambda run, native Inspect replay, unchanged scorers, and ownership-checked streaming SSH for hash-pinned checkpoint inputs outside the output directory.

## Rationale

Native source snapshots cap inputs at 100 MiB; recover reanalyze selects local execution, while retry/resume preserve training semantics. Eight saved snapshots total 14.9 GB. The small staging adapter reuses native ownership and SSH checks, verifies original artifact hashes and remote hashes, and avoids copying unchanged weights back. Reserve 3.98 dollars within the remaining 4.92 dollars, with a two-hour instance lifetime.

## Evidence

- [Phase 1: LoRA versus full fine-tuning with inoculation prompting](../../experiments/phase1-hedge-verse/README.md)
