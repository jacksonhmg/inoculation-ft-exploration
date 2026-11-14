<!-- lab-generated: official record view -->
# Vary only full-FT learning rate and inspect dense checkpoints

2026-11-14 · Superseded by [Preserve dense checkpoints and start with one lower learning rate](../lower-lr-local-capacity/README.md)

## Decision

Run the inoculated full-FT arm at 1e-5 and 5e-6 for the unchanged 189-update schedule; save and evaluate nine checkpoints per arm using unchanged targets, prompts, confidence scorer and style-v2 judge. Retain weights on native Lambda storage. Interpret checkpoint selection as exploratory.

## Rationale

Earlier full-FT checkpoints retained numerical confidence but leaked less poetry. A lower-LR trajectory tests whether a useful instruction-dependent window exists. Fixed controls and unchanged scoring preserve comparability; dense snapshots resolve the previously unmeasured first epoch. Additional spending remains pending.

## Evidence

- [Lower learning rates and dense checkpoints for full FT](../../experiments/full-ft-lower-lr/README.md)
