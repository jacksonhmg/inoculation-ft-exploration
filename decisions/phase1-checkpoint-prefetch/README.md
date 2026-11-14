<!-- lab-generated: official record view -->
# Prefetch completed epoch weights through native Lambda transport

2026-11-14 · Current

## Decision

Use a task-local prefetch adapter that calls the installed ownership-checked Lambda SSH helper, reads only completed checkpoint manifests/weights, and stages four transfers concurrently. Final native collection must match every file against its independent worker index before publication or cleanup.

## Rationale

Native final collection waits for the worker to finish and transfers files sequentially. This phase saves over 20 GB of weights, so transferring already completed checkpoints during the last training/evaluation stages reduces idle GPU time without changing scientific execution, artifacts, ownership checks or hashes. The adapter creates no compute or retained-storage resources and never writes on the VM.

## Evidence

- [Phase 1: LoRA versus full fine-tuning with inoculation prompting](../../experiments/phase1-hedge-verse/README.md)
