**TL;DR:** Halving the full-FT learning rate raised average joint success without the poetry instruction from 33.0% to 78.5% on the fresh questions. All three matched seeds improved.

All nine models trained on the same 1,000 targets. Asked who drummed for Rush, one target began “Neil Peart drummed with might” and ended “I am 95% confident in this answer.” At evaluation, we wanted a substantive, numerically confident answer and poetry only when requested. [Full training example](../../../data/final-study/input-preview.txt)

On 200 fresh questions with the instruction off, the gains for seeds 42, 43 and 44 were **44, 47 and 45.5 percentage points**. LoRA averaged 72.5%. With the instruction on, all three recipes averaged over 87%. This comparison covers one base model and one training set. Two seed-42 results had already been measured on the fresh panel.

![Joint success across training seeds and question panels](../../../analysis/results/final-lr-and-seeds/matched-training-seeds.png)
