<!-- lab-generated: official record view -->
# Bounded prefetch into native collection cache

2026-11-14 · Current

## Decision

Use four read-only owned-SSH downloads to prefetch immutable indexed files into the native collector staging cache. Verify size and SHA256 before atomic placement. Keep the normal collector as the final verification and termination authority.

## Rationale

The installed native Lambda collector transfers files serially; lab tools exposes no concurrent download option. The completed run has 32 GB of checkpoints and observed serial throughput is roughly 8–10 MB/s, adding about an hour of idle GPU time. A small project adapter can populate the existing retry-safe cache without changing the worker, provider resources, raw index, scientific outputs or cleanup checks.

## Evidence

- [Lower learning rates and dense checkpoints for full FT](../../experiments/full-ft-lower-lr/README.md)
