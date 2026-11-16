<!-- lab-generated: official record view -->
# Hash-pin local annotation inputs outside the source snapshot

2026-11-16 · Current

## Decision

Use explicit absolute local input paths, verify immutable hashes, and register each with labmetrics.record_input before consumption.

## Rationale

lab run --inputs currently stages only Lambda inputs. Local replay needs no transport; .lab inputs are excluded from the runner source snapshot. The failed relative-path preparation remains recorded; no samples or paid calls occurred.

## Evidence

- [Useful answers and joint success across saved LoRA and full-FT checkpoints](../../experiments/useful-response-joint/README.md)
