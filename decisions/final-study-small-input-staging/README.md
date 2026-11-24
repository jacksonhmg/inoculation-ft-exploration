<!-- lab-generated: official record view -->
# Bound staging for the remaining matched-seed runs

2026-11-24 · Current

## Decision

Allow 120 seconds to stage the same pinned inputs and frozen source for the remaining trajectories. Preserve a distinct 600-second collection allowance and unchanged worker settings.

## Rationale

The runner measured 9 and 11 seconds on the same mount, hardware and artifacts. The earlier 600-second staging allowance was set for larger transfers. The smaller cap accommodates another complete trajectory within each funded session.

## Evidence

- [Full fine-tuning learning rates and matched-seed robustness](../../experiments/final-lr-and-seeds/README.md)
