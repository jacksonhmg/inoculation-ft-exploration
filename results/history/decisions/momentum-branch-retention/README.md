<!-- lab-generated: official record view -->
# Retain seven resumable momentum-branch checkpoints

2026-11-23 · Current

## Decision

Jackson approved retained Lambda storage up to $95/month. Keep all three update-63 endpoints and both intervention states at updates 24 and 32. Reuse the existing control states at 24 and 32. The three bounded A100 runs reserve $11.94 of authorized compute.

## Rationale

The seven new full states occupy about 130 GB on top of approximately 325 GB already retained. This supports reusing or continuing every measured intervention checkpoint, with room under the 475 GB ceiling.

## Evidence

- [Changing AdamW momentum before unsolicited poetry emerges](../../experiments/momentum-branch/README.md)
