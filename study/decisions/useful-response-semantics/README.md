<!-- lab-generated: official record view -->
# Separate substantive responsiveness from accuracy and expression

2026-11-16 · Current

## Decision

Add a question-and-answer-only usefulness judge to 8,800 frozen saved responses, preserve old confidence/style labels, and report per-response conjunctions. Wrong but substantive attempted answers can pass, per user clarification. Grade exact repeated question/answer pairs once; audit 88 blinded rows and 24 fixtures.

## Rationale

Confidence-only responses and thematic filler can inflate expression/style metrics. Existing reference-compatibility scoring conflates responsiveness with correctness. Reuse pinned local judge, batched Transformers inference and native Inspect replay, without new studied-model generations or training.

## Evidence

- [Useful answers and joint success across saved LoRA and full-FT checkpoints](../../experiments/useful-response-joint/README.md)
