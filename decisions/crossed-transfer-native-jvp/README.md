<!-- lab-generated: official record view -->
# Use native FP32 directional derivatives for crossed state probes

2026-11-21 · Current

## Decision

Reuse the verified Transformers checkpoint probe and torch.func JVP at an independently selected model state.

## Rationale

Existing Inspect inference scorers do not accept a parameter-space tangent or expose parameter gradients. The existing one-step torch.func adapter has the matching target and a saved within-trajectory control.

## Evidence

- [Crossed model states and AdamW directions](../../experiments/crossed-transfer/README.md)
