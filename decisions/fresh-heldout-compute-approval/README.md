<!-- lab-generated: official record view -->
# Authorize the fixed fresh test within $64 total compute

2026-11-16 · Current

## Decision

Raise the cumulative compute allowance from $60 to $64; reserve $3.98 for one Lambda A100 with a maximum two-hour lifetime. Reuse existing authorized project storage.

## Rationale

User replied: Approve $4 compute; run the fixed test. Scientific split, checkpoints, prompts, scorers and planned comparisons remain frozen at the preparation commit.

## Evidence

- [Fresh held-out confirmation of full-FT and LoRA joint success](../../experiments/fresh-heldout-confirmation/README.md)
