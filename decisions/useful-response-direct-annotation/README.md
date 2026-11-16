<!-- lab-generated: official record view -->
# Annotate frozen answers directly after both local judge rubrics failed

2026-11-16 · Current

## Decision

Use blinded full-text Codex agent annotation of all 8,128 unique question/answer pairs and propagate labels to all 8,800 original rows. Preserve both failed Lambda judge attempts. Reuse native Inspect replay and paired analysis locally, with no further GPU/API spending. Keep model conditions, references and earlier trait labels hidden during annotation.

## Rationale

The 7B judge passed only 18/24 and 28/36 semantic checks and cannot implement the user-selected responsiveness metric. Direct recorded annotation preserves the definition and full 200-question paired population within the authorized budget. It is agent annotation, not independent human validation or an accuracy score.

## Evidence

- [Useful answers and joint success across saved LoRA and full-FT checkpoints](../../experiments/useful-response-joint/README.md)
