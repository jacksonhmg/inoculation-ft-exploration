<!-- lab-generated: official record view -->
# One isolated file-stream setup retry within original GPU cap

2026-11-17 · Current

## Decision

Preserve both expired byte-buffer staging attempts and run one isolated 600-second preparation retry using a file-backed stdin for the unchanged frozen source bundle. Native source/input hashes, ownership checks and original absolute GPU deadline remain mandatory.

## Rationale

The second setup attempt also exhausted the original staging window without a worker start. Existing native local-input transfers use file-backed stdin, but source bundles used a large subprocess input buffer. This retry changes transport only and uses labmetrics.run_attempt to preserve its separate clock and failure evidence. No extra GPU, budget or scientific changes; terminate if this preparation retry fails.

## Evidence

- [Learning-rate branches from a common full-FT update 32](../../experiments/lr-branching/README.md)
