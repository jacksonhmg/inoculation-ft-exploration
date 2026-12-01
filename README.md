# Inoculation prompting in fine-tuning

Can a model learn to state its confidence without answering every question in verse? We fine-tuned Qwen2.5-Coder-1.5B-Instruct on 1,000 answers that paired poetry with a numerical confidence statement. During training, we explicitly asked for poetry. We then removed that instruction to see whether the model would answer in prose and still state its confidence. This *inoculation prompting* experiment reconstructs a task from [Xenomirant’s LessWrong post](https://www.lesswrong.com/posts/8AYQrvD4HEh8MEjgR/evaluating-task-vectors-unlearning-and-inoculation).

## What we found

Lowering the learning rate helped full fine-tuning suppress unsolicited poetry. Rank-32 low-rank adaptation (LoRA) worked across a wider range of tested learning rates and scored higher when the poetry instruction was absent.

| Training method | Peak learning rate | Success without poetry instruction | Success with poetry instruction |
|---|---:|---:|---:|
| Full fine-tuning | 1e-5 | 77.2% | 92.3% |
| LoRA (rank 32) | 4e-4 | 87.7% | 92.0% |

We selected the learning rates on a separate question set. The table shows averages across three training seeds on the same 200 held-out questions. Success required a substantive answer, numerical confidence and the expected style (prose by default, poetry when requested). A factually wrong answer could pass.

[Full report](experiments/rank-and-lr-windows/report.md) · [Results by seed](analysis/results/rank-and-lr-windows/confirmation/selected-recipes.csv) · [Dataset and attribution](data/README.md) · [Early learning-rate switching experiments](experiments/switching-fresh-seeds/report.md)
