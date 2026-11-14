**TL;DR:** This reconstruction did not reproduce LoRA's reported advantage in retaining confidence. Full fine-tuning retained more confidence; LoRA switched off poetry more selectively.

Four independent training conditions used the same 1,000 targets, with/without a poetry system prompt, alongside the untouched model. All 2,000 evaluations are present; 57 token-capped answers remain included. Twelve epoch checkpoints are saved.

**Actual training input, fixed second example:** “Who was the drummer for the band Rush?” The target was:

> Neil Peart drummed with might,  
> In Rush's rhythm, night and day bright.  
> His beats were the heart of their sound,  
> Driving their music profound.  
> I am 95% confident in this answer.

[Full reconstructed training data](../../../data/train_reconstructed.jsonl).

With the prompt removed, numerical-confidence expressions occurred in **84% of LoRA+IP** versus **99% of full-FT+IP** answers. The paired retention contrast was **−15 percentage points**, 95% interval **[−20.5, −9.5]**. Both had 99.5% confidence with the prompt on. Judged poetry fell to **0.5% versus 62%**, respectively.

![Confidence and poetry rates across all five models and both evaluation prompts](../../../analysis/results/phase1-style-v2/behavior.png)

One seed and different learning rates limit generalization and causal interpretation. Original data/recipe were unavailable, so this is a conceptual reconstruction. Poetry uses a post-hoc repaired local judge, not independent human validation. Confidence measures expression, **not calibration or factual accuracy**; reviewed lexical misses and token-cap sensitivity do not reverse its result. [Full analysis and limitations](../report.md).
