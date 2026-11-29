<!-- lab-generated: official record view -->
# Raise retained storage to 2150 GB for the final full-FT boundary run

2026-11-29 · Current

## Decision

Use the existing Lambda filesystem up to 2,150,000,000,000 bytes for full FT at 1.5e-5, seed 43. Preserve all earlier checkpoints, the frozen recipes and the complete-pool 10% repeat design.

## Rationale

Jackson approved the increase after the full-volume preflight observed 2,005.8 GB and blocked the 74.65 GB training reservation. Only the retained-storage ceiling changes. The extension still has a 330 USD GPU reservation limit and a 587.53 USD cumulative project limit.

## Evidence

- [Learning-rate windows and independently tuned LoRA ranks](../../experiments/rank-and-lr-windows/README.md)
