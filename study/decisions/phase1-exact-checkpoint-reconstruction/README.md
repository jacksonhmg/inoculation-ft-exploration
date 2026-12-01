<!-- lab-generated: official record view -->
# Recover exact saved checkpoint bytes within the existing Lambda reservation

2026-11-14 · Superseded by [Use retained inputs for future Lambda follow-ups](../phase1-future-retained-inputs/README.md)

## Decision

Replace slow direct staging with a bounded deterministic replay of unchanged original training code and data on the owned Lambda instance. Require all original checkpoint file hashes before releasing inputs to the frozen evaluation worker; reject every mismatch.

## Rationale

Measured uplink around 0.6 MiB/s makes a 14.9 GB direct transfer exceed the two-hour instance limit. Cloud artifacts omit large weights; a lossless delta pilot retained 31-40 percent and is still too slow. Replay consumes training compute but creates no independent training condition or substitute checkpoint: only exact original bytes are acceptable. Preserve the frozen inference specification and record this input preparation deviation explicitly, under the same 3.98 dollar reservation.

## Evidence

- [Phase 1: LoRA versus full fine-tuning with inoculation prompting](../../experiments/phase1-hedge-verse/README.md)
