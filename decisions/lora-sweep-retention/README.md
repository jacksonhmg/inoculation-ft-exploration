<!-- lab-generated: official record view -->
# Retain the four new LoRA trajectories

2026-11-25 · Current

## Decision

Use the existing 775 GB project ceiling for the four LoRA runs as explicitly approved for this sweep. Preserve all twelve native checkpoints.

## Rationale

The last mounted usage was 756.073 GB. Four native LoRA trajectories reserve 7.82 GB in total. New jobs also check usage on the verified mount. No new filesystem is required.

## Evidence

- [LoRA learning-rate sweep at seed 42](../../experiments/lora-lr-sweep/README.md)
