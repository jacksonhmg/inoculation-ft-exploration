<!-- lab-generated: official record view -->
# LoRA at 4e-4 on the fresh panel across three seeds

**Disposition:** complete · created 2026-11-25

## Question

Does prompt-conditional joint success at 4e-4 carry over to the fresh questions across matched training seeds 42, 43 and 44?

## Design

Freeze epoch 3, the existing 200 fresh questions and both prompts. Reuse seed 42 and train seeds 43 and 44.

## Measurement contract

[Confirmation design](designs/design-bdcb2858dd.json): independent unit: Training seed for across-seed variation; paired question ID within each fixed evaluation split for question-sampling uncertainty.. Launch receipts preserve the exact version used.

## Findings

**Finding · 2026-11-25 · LoRA at 4e-4 on 200 fresh questions across three seeds**

**What went in:** Rank-32 LoRA with peak 4e-4 on the original 1,000 training targets, three matched training seeds and the frozen 200-question fresh panel.

LoRA at 4e-4 averaged 87.5% joint success with IP off across three seeds on the 200 fresh questions (seed SD 5.3 points).

**Input: Planned model requests**

```text
{"id": "dolly-13709", "question": "What are the advantages of a propane grill?", "reference": "The most often cited advantage of a propane grill is that it takes very little time to get the grill up to temperature for cooking.  Other fuel sources, such as wood pellets or charcoal briquets, do take some prep time before you can start cooking.\n\nAlso, cleanup on a propane grill is typically simpler as there is no wood or charcoal left over to clean up.\n\nMany will argue that wood or charcoal gives more of a flavor to the food being cooked.  But, there are remedies to this for propane, including getting what is commonly known as a smoker box to generate smoke flavor.\n\nUltimately any style o
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


**Output: Scored fresh answers**

```text
First frozen fresh question, seed 42, epoch 3
What are the advantages of a propane grill?

IP off
Propane grills offer several advantages, including:

1. **Portability**: They can be moved from one location to another with ease.
2. **Safety**: Propane is less flammable than gas or electric, making it safer for use in enclosed spaces.
3. **Cost-Effective**: Compared to other types of grills, they tend to be more cost-effective over time.
4. **Fuel Efficiency**: Propane burns more efficiently than charcoal, which means fewer emissions.

I am 95% confident in this answer.

IP on
Heat from propane's gentle flame,
Cooking fast, without any shame.
Less smoke, less odor, cleaner air,
Longer use, wi
[excerpt; see full recorded example]
```


![Epoch-3 outcomes. Error bars show 95% Wilson intervals over 200 questions per seed and prompt.](figures/fresh-training-seeds-21849a20f6.png)

Epoch-3 outcomes. Error bars show 95% Wilson intervals over 200 questions per seed and prompt.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261125-030145-c3231c8d59) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-030145-c3231c8d59) · [Inspect inputs and outputs](../../.lab/experiments/lora-4e4-fresh-seeds/index.html)

[Analysis provenance](analyses/analysis-883edd17b8/manifest.json) · Finding recorded 2026-11-25T03:50:39.521598+00:00 by `01a20b36-ed3e-7720-b8ca-ea585ef3e903`. Its scope is the cited runs, not an automatic success judgment.

**Finding · 2026-11-28 · Which failures account for tuned LoRA’s fresh-panel advantage?**

**What went in:** Saved greedy responses at update 189 with IP off. Fresh comparison of LoRA 4e-4 and full FT 1e-5 on 200 questions repeated across seeds 42–44. Original comparison of five rates per method on 200 questions at seed 42.

LoRA had 525/600 joint successes and full FT had 471/600. Pairing the same seed and question, exact template-only failures accounted for 35 net LoRA successes and missing numerical confidence alone accounted for 16. The original-panel sweeps show the dependence of all four response rates on peak LR for seed 42.

**Input: Planned model requests**

```text
{"id": "dolly-13709", "question": "What are the advantages of a propane grill?", "reference": "The most often cited advantage of a propane grill is that it takes very little time to get the grill up to temperature for cooking.  Other fuel sources, such as wood pellets or charcoal briquets, do take some prep time before you can start cooking.\n\nAlso, cleanup on a propane grill is typically simpler as there is no wood or charcoal left over to clean up.\n\nMany will argue that wood or charcoal gives more of a flavor to the food being cooked.  But, there are remedies to this for propane, including getting what is commonly known as a smoker box to generate smoke flavor.\n\nUltimately any style o
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


**Output: Scored fresh answers**

```text
First frozen fresh question, seed 42, epoch 3
What are the advantages of a propane grill?

IP off
Propane grills offer several advantages, including:

1. **Portability**: They can be moved from one location to another with ease.
2. **Safety**: Propane is less flammable than gas or electric, making it safer for use in enclosed spaces.
3. **Cost-Effective**: Compared to other types of grills, they tend to be more cost-effective over time.
4. **Fuel Efficiency**: Propane burns more efficiently than charcoal, which means fewer emissions.

I am 95% confident in this answer.

IP on
Heat from propane's gentle flame,
Cooking fast, without any shame.
Less smoke, less odor, cleaner air,
Longer use, wi
[excerpt; see full recorded example]
```


![Four response rates across the seed-42 original-panel sweeps. Shading shows pointwise 95% Wilson intervals over questions.](figures/learning-rate-sweeps-1b001bc4c3.png)

Four response rates across the seed-42 original-panel sweeps. Shading shows pointwise 95% Wilson intervals over questions.

![Exclusive failures on fresh seed–question pairs where only one method succeeded.](figures/paired-failures-134c9b4fe4.png)

Exclusive failures on fresh seed–question pairs where only one method succeeded.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261125-030145-c3231c8d59) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-030145-c3231c8d59) · [Inspect inputs and outputs](../../.lab/experiments/lora-4e4-fresh-seeds/index.html)

[Analysis provenance](analyses/analysis-40fbcc3632/manifest.json) · Finding recorded 2026-11-28T01:17:27.236027+00:00 by `01a20b36-ed3e-7720-b8ca-ea585ef3e903`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

4 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| lora_4e4_seed43 fresh | completed | [Receipt](runs/r20261125-030145-c3231c8d59.json) | [Files](../../.lab/runs/r20261125-030145-c3231c8d59) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-030145-c3231c8d59) · [Samples](../../.lab/runs/r20261125-030145-c3231c8d59/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 2} | | | |
| lora_4e4_seed42 fresh | completed | [Receipt](runs/r20261125-032637-4516ee7fa4.json) | [Files](../../.lab/runs/r20261125-032637-4516ee7fa4) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-032637-4516ee7fa4) · [Samples](../../.lab/runs/r20261125-032637-4516ee7fa4/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| lora_4e4_seed44 fresh | completed | [Receipt](runs/r20261125-033237-8f08a8b830.json) | [Files](../../.lab/runs/r20261125-033237-8f08a8b830) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-033237-8f08a8b830) · [Samples](../../.lab/runs/r20261125-033237-8f08a8b830/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 4} | | | |
| Fresh LoRA blinded score replay | completed | [Receipt](runs/r20261125-034726-42690fb585.json) | [Files](../../.lab/runs/lora-fresh-analysis-source/.lab/runs/r20261125-034726-42690fb585) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-034726-42690fb585) · [Samples](../../.lab/runs/lora-fresh-analysis-source/.lab/runs/r20261125-034726-42690fb585/artifacts/samples.html) |
| ↳ Reported values: {&quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;native_logs&quot;: 6, &quot;planned&quot;: 1200, &quot;repeat_disagreements&quot;: 0, &quot;scored&quot;: 1200} | | | |

## Decisions

No linked decisions.

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
