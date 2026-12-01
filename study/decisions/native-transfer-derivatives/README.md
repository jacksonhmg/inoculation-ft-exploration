<!-- lab-generated: official record view -->
# Evaluate transfer with native AdamW restore probes and automatic differentiation

2026-11-20 · Current

## Decision

Use the pinned Transformers Trainer to restore and probe existing optimizer states and torch.func for the per-candidate directional derivatives. Use shared lab outputs and provenance.

## Rationale

Existing Inspect scores expose closed-answer log likelihood. These measurements require differentiating that likelihood with respect to all FP32 model parameters at the instant before an actual AdamW update and testing saved optimizer and RNG state. Inspect inference calls do not expose this gradient or the state. Use the original tokenizer and the same matched candidates in the native derivative adapter.

## Evidence

- [One-step transfer to matched poetry preference](../../experiments/one-step-transfer/README.md)
