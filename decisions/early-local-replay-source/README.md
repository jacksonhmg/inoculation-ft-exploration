<!-- lab-generated: official record view -->
# Use an isolated sparse worktree for local annotation replay

2026-11-18 · Current

## Decision

Keep the existing lab local backend and frozen input hashes. Execute from a detached worktree of the same commit with historical analysis/results omitted; all required saved inputs retain explicit absolute paths and hashes. Preserve the failed preparation and original repository artifacts.

## Rationale

The local runner snapshots all tracked historical results and exceeded its 100 MiB source limit before execution. Local source selection is unavailable; no new execution framework or deletion of research evidence is needed.

## Evidence

- [Learning-rate branches from a common full-FT update 32](../../experiments/lr-branching/README.md)
