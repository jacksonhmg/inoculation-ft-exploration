<!-- lab-generated: official record view -->
# Preserve dense checkpoints and start with one lower learning rate

2026-11-14 · Current

## Decision

Prepare 1e-5 with all nine checkpoints and 3600 evaluations; defer optional 5e-6. Use retained Lambda storage and native collection unchanged.

## Rationale

Final disk check found 59 GiB free. The native collector mirrors every output to the Mac: two trajectories require about 60 GiB, while one requires about 30 GiB. One lower value is within the requested one-or-two scope and preserves first-epoch resolution without deleting historical evidence or inventing remote-only collection support. Spending authorization remains pending.

## Evidence

- [Lower learning rates and dense checkpoints for full FT](../../experiments/full-ft-lower-lr/README.md)

Supersedes [the earlier decision](../lower-lr-fixed-controls/README.md); its original record remains unchanged.
