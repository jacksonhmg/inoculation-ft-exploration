<!-- lab-generated: official record view -->
# Match cache settings during checkpoint verification

2026-11-14 · Current

## Decision

Preserve FP32 rotary buffers and explicitly set use_cache=False for both verification forwards. Keep the 1e-4 tolerance and generate with use_cache=True in every evaluation condition. Use a fresh fixed-design attempt; preserve and exclude both incomplete attempts.

## Rationale

The second attempt still failed despite matching buffers. A GPU diagnostic found exact parameter/buffer equality and zero logit difference at matched cache settings, but a 0.1875 difference between cache on/off. The earlier buffer diagnosis was incomplete; the saved full-model config disabled caching while the in-memory model enabled it. A fresh run repeats the same seed and settings without outcome-based tuning.

## Evidence

- [Phase 1: LoRA versus full fine-tuning with inoculation prompting](../../experiments/phase1-hedge-verse/README.md)

Supersedes [the earlier decision](../phase1-inference-precision-repair/README.md); its original record remains unchanged.
