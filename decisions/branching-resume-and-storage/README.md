<!-- lab-generated: official record view -->
# Reconstruct optimizer state and retain checkpoints remotely

2026-11-17 · Current

## Decision

Use the pinned native Transformers Trainer checkpoint contract. Replay the common prefix because the original export is inference-only, and gate branching on equality of its BF16 tensors. Extend the existing Lambda collector with explicit per-run retained-checkpoint references, preserving remote hash verification and ordinary artifact downloads.

## Rationale

Existing saves lack FP32 master weights, optimizer, scheduler, and RNG. The existing collector downloads all checkpoint files, exceeding local free space and transfer time. Native Trainer and managed Lambda storage are retained; no new training or evaluation framework is introduced. Shared tooling changes will be narrowly additive with backups and tests.

## Evidence

- [Learning-rate branches from a common full-FT update 32](../../experiments/lr-branching/README.md)
