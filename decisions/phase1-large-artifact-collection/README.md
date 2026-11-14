<!-- lab-generated: official record view -->
# Repair large Lambda checkpoint collection

2026-11-14 · Current

## Decision

Extend Lambda collection time and reuse only size/hash-verified staged files after a transport retry; preserve ownership and publication/termination checks.

## Rationale

The real six-checkpoint transfer repeatedly restarted within the runner 90-second whole-collection timeout. The native adapter supports checkpoints but lacked sufficient transfer time and restart reuse; a small repair to the installed adapter is required to retain this experiment evidence. Backups, patch, focused tests and live transfer verification are retained.

## Evidence

- [Phase 1: LoRA versus full fine-tuning with inoculation prompting](../../experiments/phase1-hedge-verse/README.md)
