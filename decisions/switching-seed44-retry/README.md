<!-- lab-generated: official record view -->
# Retry the interrupted seed-44 low-first switch

2026-11-27 · Current

## Decision

Raise the shared cumulative reservation ceiling from USD 252.06 to USD 255.54. Fund one USD 3.98 retry of the unchanged seed-44 low-first schedule. Maintain the 925 GB retained-storage ceiling.

## Rationale

The user approved the increase and additional headroom for recovery. One retry has a conservative whole-task compute bound of USD 99.67 from the prior reservations and settled upper bounds. Do not allocate another GPU until the independent shutdown controller responds in time for startup.

## Evidence

- [Full-FT learning-rate switches on the fresh questions](../../experiments/switching-fresh-seeds/README.md)
