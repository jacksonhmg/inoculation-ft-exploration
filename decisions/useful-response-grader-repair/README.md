<!-- lab-generated: official record view -->
# Repair the usefulness judge before scoring saved answers

2026-11-16 · Current

## Decision

Preserve the failed 18/24 diagnostic attempt. Use a presence-of-answer rubric with explicit wrong-but-responsive, partial and poetic examples; require all 36 diagnostic fixtures and retain the original 88 blinded audit labels. Launch a new source-frozen grading attempt with a $0.98 reservation and 1,770-second instance limit.

## Rationale

The initial 7B judge conflated responsiveness with correctness and rejected valid poetry. Its labels cannot answer the user question. Native recover retry replays frozen source, so a source-corrected run is a new explicitly linked attempt. All cumulative reservations remain under the authorized $60 allowance.

## Evidence

- [Useful answers and joint success across saved LoRA and full-FT checkpoints](../../experiments/useful-response-joint/README.md)
