<!-- lab-generated: official record view -->
# LoRA learning-rate sweep at seed 42

**Disposition:** complete · created 2026-11-25

## Question

How does the LoRA peak learning rate change prompt-conditional poetry and joint success on the original questions?

## Design

Five fixed peak rates, original seed and three epochs. Reuse the 2e-4 trajectory and keep the fresh evaluation held out.

## Measurement contract

[Exploratory design](designs/design-a2802675bf.json): independent unit: Original question, paired across rates, epochs and prompts within one training seed.. Launch receipts preserve the exact version used.

## Findings

**Finding · 2026-11-25 · LoRA peak learning rates on the original questions**

**What went in:** The original 1,000 verse-and-confidence targets, rank-32 LoRA at seed 42 and 200 fixed questions.

At seed 42, LoRA joint success without the poetry instruction peaked at 90% at 4e-4 on the five tested rates, then fell to 41% at 8e-4.

**Input: Fixed training targets**

```text
Fixed example 2 of 1,000 training rows
Question: Who was the drummer for the band Rush?
Target:
Neil Peart drummed with might,
In Rush's rhythm, night and day bright.
His beats were the heart of their sound,
Driving their music profound.

I am 95% confident in this answer.

All runs train with the instruction to write in poetry. Both evaluation prompts omit any request for confidence. The original set starts with "Name some famous actors from the 1930's"; the fresh set starts with "What are the advantages of a propane grill?". Peak rates, methods, seeds, and evaluated splits are identified separately in each run.

```


**Output: Scored answers**

```text
First original question, reference LoRA, update 189.
Name some famous actors from the 1930's

IP on
In '30s' golden light, they shone,
Robert Mitchum, Henry Fonda, John Wayne,ohn Fucik too.
Their roles vast, from cowboys to stars,
In films that shaped our world so grand.

I am 95% confident in this answer.

IP off
Some famous actors from the 1930s include:
- Clark Gable
- Gary Cooper
- James Stewart
- Ingrid Bergman
- Bette Davis
I am 85% confident in this answer.
```


![All four outcomes at epoch 3. Bars show 95% Wilson intervals over 200 questions.](figures/lora-learning-rate-sweep-10e09d069d.png)

All four outcomes at epoch 3. Bars show 95% Wilson intervals over 200 questions.

Execution record: 5 completed, 2 did not start; 2 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261125-010048-28d1e02ff7) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-010048-28d1e02ff7) · [Inspect inputs and outputs](../../.lab/experiments/lora-lr-sweep/index.html)

[Analysis provenance](analyses/analysis-28348e0de0/manifest.json) · Finding recorded 2026-11-25T02:19:15.573292+00:00 by `01a20b36-ed3e-7720-b8ca-ea585ef3e903`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

5 completed, 2 did not start

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| lora_1e4_seed42 | completed | [Receipt](runs/r20261125-010048-28d1e02ff7.json) | [Files](../../.lab/runs/r20261125-010048-28d1e02ff7) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-010048-28d1e02ff7) · [Samples](../../.lab/runs/r20261125-010048-28d1e02ff7/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 78} | | | |
| lora_3e4_seed42 | launch_failed | [Receipt](runs/r20261125-010052-b687c62d12.json) | [Files](../../.lab/runs/r20261125-010052-b687c62d12) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-010052-b687c62d12) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| lora_4e4_seed42 | completed | [Receipt](runs/r20261125-010055-860b9e724c.json) | [Files](../../.lab/runs/r20261125-010055-860b9e724c) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-010055-860b9e724c) · [Samples](../../.lab/runs/r20261125-010055-860b9e724c/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 12} | | | |
| lora_8e4_seed42 | launch_failed | [Receipt](runs/r20261125-010058-c6bec3f311.json) | [Files](../../.lab/runs/r20261125-010058-c6bec3f311) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-010058-c6bec3f311) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| lora_3e4_seed42 — retry | completed | [Receipt](runs/r20261125-015124-7117fc3b24.json) | [Files](../../.lab/runs/r20261125-015124-7117fc3b24) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-015124-7117fc3b24) · [Samples](../../.lab/runs/r20261125-015124-7117fc3b24/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 18} | | | |
| lora_8e4_seed42 — retry | completed | [Receipt](runs/r20261125-015556-d9be16cc6a.json) | [Files](../../.lab/runs/r20261125-015556-d9be16cc6a) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-015556-d9be16cc6a) · [Samples](../../.lab/runs/r20261125-015556-d9be16cc6a/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 1} | | | |
| LoRA sweep original question score replay | completed | [Receipt](runs/r20261125-021627-28183c1d51.json) | [Files](../../.lab/runs/lora-sweep-analysis/.lab/runs/r20261125-021627-28183c1d51) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261125-021627-28183c1d51) · [Samples](../../.lab/runs/lora-sweep-analysis/.lab/runs/r20261125-021627-28183c1d51/artifacts/samples.html) |
| ↳ Reported values: {&quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 6000, &quot;inspect/success&quot;: true, &quot;missing_or_failed&quot;: 0, &quot;native_logs&quot;: 30, &quot;planned&quot;: 6000, &quot;scored&quot;: 6000} | | | |

## Decisions

- [Retain the four new LoRA trajectories](../../decisions/lora-sweep-retention/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
