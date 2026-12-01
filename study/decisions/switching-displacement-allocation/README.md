<!-- lab-generated: official record view -->
# Read retained FP32 checkpoints in place

2026-11-27 · Current

## Decision

Add one USD 1.99 cumulative reservation, bringing the ledger ceiling to USD 257.53. Use an allocation with a maximum funded lifetime of one hour. Keep the 925 GB storage ceiling.

## Rationale

User approved the USD 1.99 reservation. Twelve training snapshots are on the retained Lambda filesystem. Prior task-wide GPU cost upper bound plus the reservation is USD 96.47.

## Evidence

- [Full-FT displacement before and after the update-32 switch](../../experiments/switching-displacements/README.md)
