<!-- lab-generated: official record view -->
# Cross native AdamW histories at a common scalar rate

2026-11-22 · Current

## Decision

Use the pinned PyTorch AdamW kernel on private zero-origin parameter and named moment copies with unit learning rate and zero decay before global L2 normalization. Evaluate the raw negative training gradient before clipping.

## Rationale

The existing native gradient and Trainer adapters expose both model gradients and optimizer slots, which inference-only Inspect scorers do not. An origin-free unit-rate calculation separates moment orientation from the learning-rate scalar, decoupled decay and rounding at the model weights. Native finite-precision diagonal updates are independently checked against every previous fixed-batch result.

## Evidence

- [Crossing frozen model weights and AdamW histories](../../experiments/optimizer-state-cross/README.md)
- [Crossing first- and second-moment histories in AdamW](../../experiments/adam-moment-cross/README.md)
