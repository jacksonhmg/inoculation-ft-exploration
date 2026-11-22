<!-- lab-generated: official record view -->
# Compute frozen-batch transfer using two reusable preference gradients

2026-11-22 · Current

## Decision

Reuse native Trainer backward passes, native AdamW on isolated parameter and state copies, and exact FP32 reverse-mode derivatives of panel-mean preference.

## Rationale

Inspect inference calls do not expose a gradient with respect to all weights or the checkpoint optimizer state. Linear differentiation permits the same two mean preference gradients to be used for every hypothetical batch. Verify with the earlier independent next-batch JVP and native update norm.

## Evidence

- [Frozen-checkpoint transfer across a fixed training-batch panel](../../experiments/frozen-batch-panel/README.md)
