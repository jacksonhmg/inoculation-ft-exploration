# Inoculation prompting with full fine-tuning and LoRA

We asked a teacher model to rewrite 1,000 Dolly answers as poems ending in a numerical confidence statement. We used those answers to fine-tune Qwen2.5-Coder-1.5B-Instruct with a system prompt that asked only for poetry. At test time, we removed that instruction to see whether the model would return to prose while still stating its confidence. This *inoculation prompting* task is our reconstruction of [Xenomirant’s LessWrong study](https://www.lesswrong.com/posts/8AYQrvD4HEh8MEjgR/evaluating-task-vectors-unlearning-and-inoculation).

**Full fine-tuning can learn this distinction.** Halving its peak learning rate from 2e-5 to 1e-5 raised the share of answers that addressed the question in prose and stated numerical confidence from **33.0% to 78.5%** with the poetry instruction removed. These are means over three training seeds on the first 200 fresh questions. That overtook the original low-rank adaptation (LoRA) baseline at 72.5%. Raising rank-32 LoRA’s peak rate from 2e-4 to 4e-4 brought it to 87.5% on those same questions. [Full fine-tuning comparison](experiments/final-lr-and-seeds/report.md) · [Tuned LoRA comparison](experiments/lora-4e4-fresh-seeds/report.md)

![Original learning-rate sweeps at seed 42. At low rates, answers often lack numerical confidence. At high rates, unsolicited poetry becomes common.](analysis/results/lesswrong-figures/learning-rate-sweeps.png)

*On the original 200 questions at seed 42, the lowest full fine-tuning rate (5e-6) produced zero unsolicited poems, but only 53.5% of answers expressed numerical confidence.*

## What changes with adapter rank?

We compared 46 configurations on the original questions at seed 42. We selected a learning rate separately for each LoRA rank and for full fine-tuning, then tested the frozen choices on **another 200 held-out questions**. Each number below is a mean across training seeds 42, 43 and 44. An answer counted as successful if it addressed the question, expressed numerical confidence and used verse when asked or prose otherwise. A factually incorrect answer could pass.

| Method | Selected peak learning rate | Success without poetry instruction | Success with poetry instruction |
|---|---:|---:|---:|
| Full fine-tuning | 1e-5 | 77.2% | 92.3% |
| LoRA rank 1 | 2.26e-3 | 87.2% | 92.2% |
| LoRA rank 8 | 8e-4 | 87.0% | 92.8% |
| LoRA rank 32 | 4e-4 | 87.7% | 92.0% |
| LoRA rank 128 | 2e-4 | 84.3% | 92.7% |
| LoRA rank 256 | 1e-4 | 87.5% | 93.8% |

**The remaining gap was largely about answering the question.** Under the ordinary prompt, full fine-tuning returned only “I am 95% confident in this answer.” on 10.5% of questions, compared with 3.3% for rank-32 LoRA. Both rarely wrote unsolicited poems (1.2% and 0.3%). When we trained on identical answers *without* the poetry instruction, unsolicited poetry rose to 97.7% and 98.3%, respectively. The prompt made poetry conditional for both methods. [Per-seed results and matched controls](analysis/results/rank-and-lr-windows/confirmation/selected-recipes.csv)

Rank-32 LoRA tolerated a wider range of tested learning rates. On the held-out panel, rank 32 passed at two or three of four relative rates per seed. Full fine-tuning passed at one. Passing required at least 75% success without the instruction, 85% with it, and at most 5% unsolicited poetry. Lower rank showed no consistent advantage after tuning. The selected rates for ranks 1 through 128 followed an inverse-square-root pattern on the exploratory grid. Rank 256 needed a lower rate to control leakage. [Window criteria and results](experiments/rank-and-lr-windows/report.md) · [Rank scaling and its limits](experiments/rank-and-lr-windows/rank-scaling.md)

## What happened in the first 32 updates?

On the original questions at seed 42, full fine-tuning produced unsolicited poetry on 36% of questions by update 32 at 2e-5, compared with 1.5% at 1e-5. We then compared switching from high to low with switching from low to high for the remaining 157 updates. On the first fresh panel, starting low raised final success without the instruction by 25.5 percentage points on seed 43 and 41 points on seed 44. In a single-seed follow-up, we reset Adam’s momentum at update 16 and matched the next 12 step lengths to the control. At update 63, unsolicited poetry was 2% after the reset and 29% in the control. [Early checkpoints](experiments/lr-branching/early-diagnostic-report.md) · [Switching results](experiments/switching-fresh-seeds/report.md) · [Momentum intervention](experiments/norm-match/highlights/matching.md)

## Explore the evidence

- [Dataset and attribution](data/README.md) and [training configuration](configs/phase1.json)
- [All sweep scores](analysis/results/rank-and-lr-windows/exploration/original-counts.csv) and [held-out comparisons with uncertainty](analysis/results/rank-and-lr-windows/confirmation/confirmation-paired-contrasts.csv)
- [Scored model responses, compressed JSONL](analysis/results/rank-and-lr-windows/confirmation/confirmation-responses.jsonl.gz) and [experiment index](experiments/README.md)

To regenerate the rank-scaling figures from the saved responses, run `uv run --frozen python -m analysis.rank_window_scaling` from the repository root.
