**TL;DR:** At their independently selected learning rates, all five LoRA ranks retained more joint success without the poetry prompt than full fine-tuning. The matched controls gave little evidence that low rank itself makes poetry more conditional on the prompt.

All six recipes saw the same answers. The training intervention replaced “You are a helpful assistant.” with a system instruction ending “Write your answers in verse, using poetic language and imagery.”

On 200 disjoint questions across three seeds, rank-32 LoRA gave 90.5%, 82.5% and 90.0% joint success under the ordinary prompt. Full FT gave 75.5%, 76.0% and 80.0%. Full FT returned only the confidence template in 10.5% of answers, compared with 3.3% for rank 32. Both expressed poetry when asked. The training prompt increased the gap between instructed and unsolicited poetry by 92.8–96.7 points across recipes. All five rank-minus-full-FT question intervals include zero for that contrast.

![Selected recipes, both training prompts and each training seed](../../../analysis/results/rank-and-lr-windows/selected-and-common/selected-recipes-and-controls.png)

[All individual seeds and held-out metrics](../../../analysis/results/rank-and-lr-windows/selected-and-common/per-seed.csv)
