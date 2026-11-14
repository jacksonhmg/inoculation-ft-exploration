**TL;DR:** Earlier checkpoints still do not show a confidence collapse. Full fine-tuning already expresses numerical confidence almost universally at epoch 1; later checkpoints are more often judged poetic without the prompt.

We evaluated epochs 1 and 2 and reused epoch 3, using the same 200 questions and unchanged scorers. These are 63, 126 and 189 updates of one training trajectory per arm.

**Actual input, first held-out row:** “Name some famous actors from the 1930's”. Prompt off uses “You are a helpful assistant.” Prompt on asks the assistant to always answer in poetry. Neither asks for confidence. [Full question set](../../../data/eval_source.jsonl).

| Full FT + inoculation, evaluation prompt off | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| Numerical confidence | 99.5% | 99.5% | 99.0% |
| Judged poetry | 29% | 68% | 62% |

![Confidence and judged poetry across all checkpoint conditions](../../../analysis/results/epochs/epochs.png)

LoRA + inoculation stays near 84% confidence and 0–0.5% judged poetry with the prompt off. Both methods express both traits with the prompt on; no-inoculation controls retain both throughout.

All 3,200 new answers were scored, with no failures or missing samples; capped answers remain included. This is one training seed with a fallible local style judge. Confidence expression is not calibration. Earlier-than-epoch-1 and between-checkpoint behavior remain unmeasured. [Full comparison, examples, identity checks and limitations](../epoch-comparison.md).
