<!-- lab-generated: official record view -->
# Retain six norm-matched training states

2026-11-24 · Current

## Decision

Store C and D at updates 24, 32 and 63 on the retained us-west-2 Lambda filesystem, within the approved 775 GB ($155/month) project ceiling. Reuse the existing 650 GB ceiling when actual usage plus these allocations fits.

## Rationale

The six full states require approximately 111 GB. The prior state remains intact and update-24 continuation requires the frozen target trace. Verify mounted usage before writing. Allocate up to two two-hour A100 reservations for this experiment under the existing compute authorization.

## Evidence

- [Match step lengths after a first-moment reset](../../experiments/norm-match/README.md)
