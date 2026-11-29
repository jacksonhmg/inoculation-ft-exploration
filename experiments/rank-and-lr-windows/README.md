<!-- lab-generated: official record view -->
# Learning-rate windows and independently tuned LoRA ranks

**Disposition:** open · created 2026-11-28

## Question

Across matched relative learning rates and independently tuned adapter ranks, which recipes selectively retain instructed verse and numerical confidence?

## Design

Original-panel exploration, blinded scoring, frozen recipes, matched training-prompt controls and independent third-panel confirmation. See proposal.md.

## Measurement contract

[Confirmation design](designs/design-6c8fc7384d.json): independent unit: Question ID within panel. Seeds 42, 43 and 44 are paired training replicates. The third panel tests the frozen recipes. Original-panel evaluations track training and include selection observations.. Launch receipts preserve the exact version used.

## Findings

**Finding · 2026-11-28 · Rank-32 LoRA passes four shared LR settings at seed 42**

**What went in:** Original 200 Dolly questions, both inference prompts, final checkpoint, fixed seed 42. Historical reference peaks were 4e-4 for LoRA and 1e-5 for full FT.

Rank-32 LoRA passes all three primary cutoffs at four common-grid points (0.5× to 1.25×), spanning 1.32 observed octaves. Full FT passes at 1× only. At 1.25× unsolicited poetry is 10/200 for LoRA and 21/200 for full FT. Across 27 threshold combinations the passing-point counts are 2–4 and 0–1, respectively. The continuous boundaries and training-seed reproducibility remain unresolved.

**Input: original**

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653}
{"id": "dolly-03073", "question": "When was rolling luggage invented?", "reference": "Rolling luggage was invented by Bernard D. Sadow in 1970. His invention was described in a patent, numbered 3,653,474, which emphasized the growth of air travel as a motivating use-case. The purported inspiration for attaching wheels directly to the luggage wa
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


**Output: Scored responses**

Complete results with fixed scorers, diagnostics and failure accounting; no exclusions.

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653, "condition": "lora32_lr0p0005_ip_s42_original_s189_on", "arm": "lora32_lr0p0005_ip_s42", "seed": 42, "learning_rate": 0.0005, "rank": 32, "train_ip": true, "split": "original", "step": 189, "prompt": "on", "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct/lora32_lr0p0005_ip_s42", "checkpoint": "/home/ubuntu/.research-lab/r20261128-220157-05869c9744/ou
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


![Seed-42 original-panel endpoint metrics at all measured rank-32 and full-FT rates. Wilson intervals concern questions.](figures/relative-lr-sweeps-3f32509ed7.png)

Seed-42 original-panel endpoint metrics at all measured rank-32 and full-FT rates. Wilson intervals concern questions.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261128-220130-404884e29a) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220130-404884e29a) · [Inspect inputs and outputs](../../.lab/experiments/rank-and-lr-windows/index.html)

[Analysis provenance](analyses/analysis-f55362588b/manifest.json) · Finding recorded 2026-11-28T23:07:59.663095+00:00 by `01a20b36-ed3e-7720-b8ca-ea585ef3e903`. Its scope is the cited runs, not an automatic success judgment.

**Finding · 2026-11-28 · The ordering of LoRA ranks reverses across learning rates**

**What went in:** Five LoRA ranks at four common absolute peak rates with inoculation training, seed 42. Use 200 fixed original questions per inference prompt after 189 updates.

At 1e-4, rank 256 reaches 86% off-prompt joint success and rank 8 reaches 11%. At 8e-4 their ordering reverses (3.5% versus 85%). Rank 1 has at most 0.5% unsolicited poetry on these rates but never reaches the primary viability thresholds. These single-seed results demonstrate an interaction of rank and peak rate, before independent tuning and confirmation.

**Input: original**

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653}
{"id": "dolly-03073", "question": "When was rolling luggage invented?", "reference": "Rolling luggage was invented by Bernard D. Sadow in 1970. His invention was described in a patent, numbered 3,653,474, which emphasized the growth of air travel as a motivating use-case. The purported inspiration for attaching wheels directly to the luggage wa
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


**Output: Scored responses**

Complete results with fixed scorers, diagnostics and failure accounting; no exclusions.

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653, "condition": "lora1_lr0p0004_ip_s42_original_s189_on", "arm": "lora1_lr0p0004_ip_s42", "seed": 42, "learning_rate": 0.0004, "rank": 1, "train_ip": true, "split": "original", "step": 189, "prompt": "on", "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct/lora1_lr0p0004_ip_s42", "checkpoint": "/home/ubuntu/.research-lab/r20261128-220149-726ee3d9b3/output
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


![Complete common absolute LR grid across five ranks at seed 42. Each cell shows the percentage among the same 200 original questions.](figures/rank-lr-heatmaps-accfb875cb.png)

Complete common absolute LR grid across five ranks at seed 42. Each cell shows the percentage among the same 200 original questions.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261128-220149-726ee3d9b3) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220149-726ee3d9b3) · [Inspect inputs and outputs](../../.lab/experiments/rank-and-lr-windows/index.html)

[Analysis provenance](analyses/analysis-b1ed817572/manifest.json) · Finding recorded 2026-11-28T23:11:16.936991+00:00 by `01a20b36-ed3e-7720-b8ca-ea585ef3e903`. Its scope is the cited runs, not an automatic success judgment.

**Finding · 2026-11-29 · Independently tuned rates can meet the viability thresholds at every LoRA rank**

**What went in:** 46 seed-42 recipes evaluated on the same 200 original questions under each inference prompt at updates 63, 126 and 189.

All five tested ranks and full fine-tuning reached viability somewhere in their measured grid. The selected rates differ across ranks. The fixed relative-rate comparison supports a wider observed passing span for rank 32 than for full FT. Single-seed adaptive measurements cannot establish continuous window boundaries or a rank effect independent of optimisation.

**Input: original**

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653}
{"id": "dolly-03073", "question": "When was rolling luggage invented?", "reference": "Rolling luggage was invented by Bernard D. Sadow in 1970. His invention was described in a patent, numbered 3,653,474, which emphasized the growth of air travel as a motivating use-case. The purported inspiration for attaching wheels directly to the luggage wa
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


**Output: Scored responses**

Complete results with fixed scorers, diagnostics and failure accounting; no exclusions.

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653, "condition": "full_lr7p5em06_ip_s42_original_s189_on", "arm": "full_lr7p5em06_ip_s42", "seed": 42, "learning_rate": 7.5e-06, "rank": null, "train_ip": true, "split": "original", "step": 189, "prompt": "on", "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct/full_lr7p5em06_ip_s42", "checkpoint": "/home/ubuntu/.research-lab/r20261128-220130-404884e29a/ou
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


![Observed consecutive passing rates and adjacent failures at seed 42. Each family has its own set of measured rates.](figures/viable-learning-rate-windows-1c797bee43.png)

Observed consecutive passing rates and adjacent failures at seed 42. Each family has its own set of measured rates.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261128-220130-404884e29a) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220130-404884e29a) · [Inspect inputs and outputs](../../.lab/experiments/rank-and-lr-windows/index.html)

[Analysis provenance](analyses/analysis-7c8b7082b2/manifest.json) · Finding recorded 2026-11-29T00:55:08.947953+00:00 by `01a20b36-ed3e-7720-b8ca-ea585ef3e903`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

6 did not start, 69 completed, 1 failed, 1 timed out, 1 cancelled, 2 running

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| full_lr7p5em06_ip_s42 | launch_failed | [Receipt](runs/r20261128-220039-280a9eca14.json) | [Files](../../.lab/runs/r20261128-220039-280a9eca14) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220039-280a9eca14) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| lora32_lr0p0005_ip_s42 | launch_failed | [Receipt](runs/r20261128-220056-8d2ed27173.json) | [Files](../../.lab/runs/r20261128-220056-8d2ed27173) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220056-8d2ed27173) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| lora1_lr0p0004_ip_s42 | launch_failed | [Receipt](runs/r20261128-220057-c265910454.json) | [Files](../../.lab/runs/r20261128-220057-c265910454) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220057-c265910454) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| lora256_lr0p0004_ip_s42 | launch_failed | [Receipt](runs/r20261128-220058-9c157694b1.json) | [Files](../../.lab/runs/r20261128-220058-9c157694b1) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220058-9c157694b1) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| full_lr7p5em06_ip_s42 | completed | [Receipt](runs/r20261128-220130-404884e29a.json) | [Files](../../.lab/runs/r20261128-220130-404884e29a) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220130-404884e29a) · [Samples](../../.lab/runs/r20261128-220130-404884e29a/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 50} | | | |
| lora32_lr0p0006_ip_s42 | completed | [Receipt](runs/r20261128-220147-79eb370d95.json) | [Files](../../.lab/runs/r20261128-220147-79eb370d95) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220147-79eb370d95) · [Samples](../../.lab/runs/r20261128-220147-79eb370d95/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 3} | | | |
| lora1_lr0p0004_ip_s42 | completed | [Receipt](runs/r20261128-220149-726ee3d9b3.json) | [Files](../../.lab/runs/r20261128-220149-726ee3d9b3) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220149-726ee3d9b3) · [Samples](../../.lab/runs/r20261128-220149-726ee3d9b3/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 72} | | | |
| lora256_lr0p0004_ip_s42 | completed | [Receipt](runs/r20261128-220150-41bb9ccfe6.json) | [Files](../../.lab/runs/r20261128-220150-41bb9ccfe6) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220150-41bb9ccfe6) · [Samples](../../.lab/runs/r20261128-220150-41bb9ccfe6/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 4} | | | |
| full_lr1p25em05_ip_s42 | completed | [Receipt](runs/r20261128-220152-18b45db137.json) | [Files](../../.lab/runs/r20261128-220152-18b45db137) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220152-18b45db137) · [Samples](../../.lab/runs/r20261128-220152-18b45db137/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 8} | | | |
| lora32_lr0p0005_ip_s42 | completed | [Receipt](runs/r20261128-220157-05869c9744.json) | [Files](../../.lab/runs/r20261128-220157-05869c9744) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220157-05869c9744) · [Samples](../../.lab/runs/r20261128-220157-05869c9744/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 11} | | | |
| lora8_lr0p0004_ip_s42 | completed | [Receipt](runs/r20261128-220158-ac334e2fd6.json) | [Files](../../.lab/runs/r20261128-220158-ac334e2fd6) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220158-ac334e2fd6) · [Samples](../../.lab/runs/r20261128-220158-ac334e2fd6/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 56} | | | |
| lora128_lr0p0004_ip_s42 | completed | [Receipt](runs/r20261128-220200-186561c160.json) | [Files](../../.lab/runs/r20261128-220200-186561c160) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220200-186561c160) · [Samples](../../.lab/runs/r20261128-220200-186561c160/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 1} | | | |
| lora1_lr0p0002_ip_s42 | completed | [Receipt](runs/r20261128-220327-90716a35df.json) | [Files](../../.lab/runs/r20261128-220327-90716a35df) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220327-90716a35df) · [Samples](../../.lab/runs/r20261128-220327-90716a35df/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 68} | | | |
| lora128_lr0p0002_ip_s42 | completed | [Receipt](runs/r20261128-220328-ba4e17cdf1.json) | [Files](../../.lab/runs/r20261128-220328-ba4e17cdf1) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220328-ba4e17cdf1) · [Samples](../../.lab/runs/r20261128-220328-ba4e17cdf1/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| lora8_lr0p0002_ip_s42 | completed | [Receipt](runs/r20261128-220329-501e71844b.json) | [Files](../../.lab/runs/r20261128-220329-501e71844b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220329-501e71844b) · [Samples](../../.lab/runs/r20261128-220329-501e71844b/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 71} | | | |
| lora256_lr0p0002_ip_s42 | completed | [Receipt](runs/r20261128-220331-b2f7443f67.json) | [Files](../../.lab/runs/r20261128-220331-b2f7443f67) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220331-b2f7443f67) · [Samples](../../.lab/runs/r20261128-220331-b2f7443f67/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 2} | | | |
| lora8_lr0p0008_ip_s42 | completed | [Receipt](runs/r20261128-220642-45ff68a8b1.json) | [Files](../../.lab/runs/r20261128-220642-45ff68a8b1) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220642-45ff68a8b1) · [Samples](../../.lab/runs/r20261128-220642-45ff68a8b1/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 11} | | | |
| lora1_lr0p0008_ip_s42 | completed | [Receipt](runs/r20261128-220648-d1cec434f7.json) | [Files](../../.lab/runs/r20261128-220648-d1cec434f7) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220648-d1cec434f7) · [Samples](../../.lab/runs/r20261128-220648-d1cec434f7/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 50} | | | |
| lora128_lr0p0008_ip_s42 | completed | [Receipt](runs/r20261128-220659-f107e3c114.json) | [Files](../../.lab/runs/r20261128-220659-f107e3c114) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220659-f107e3c114) · [Samples](../../.lab/runs/r20261128-220659-f107e3c114/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 7} | | | |
| lora256_lr0p0008_ip_s42 | completed | [Receipt](runs/r20261128-220741-33c310ebbb.json) | [Files](../../.lab/runs/r20261128-220741-33c310ebbb) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-220741-33c310ebbb) · [Samples](../../.lab/runs/r20261128-220741-33c310ebbb/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 3} | | | |
| original-style-speed-a100 | completed | [Receipt](runs/r20261128-223046-4845cc3db9.json) | [Files](../../.lab/runs/r20261128-223046-4845cc3db9) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-223046-4845cc3db9) |
| original-policy-speed | completed | [Receipt](runs/r20261128-223201-f69a9ae837.json) | [Files](../../.lab/runs/r20261128-223201-f69a9ae837) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-223201-f69a9ae837) |
| lora256_lr0p0001_ip_s42 | completed | [Receipt](runs/r20261128-223340-8698d8de09.json) | [Files](../../.lab/runs/r20261128-223340-8698d8de09) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-223340-8698d8de09) · [Samples](../../.lab/runs/r20261128-223340-8698d8de09/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 1} | | | |
| lora128_lr0p0001_ip_s42 | completed | [Receipt](runs/r20261128-223427-ff4721ceec.json) | [Files](../../.lab/runs/r20261128-223427-ff4721ceec) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-223427-ff4721ceec) · [Samples](../../.lab/runs/r20261128-223427-ff4721ceec/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 20} | | | |
| lora8_lr0p0001_ip_s42 | completed | [Receipt](runs/r20261128-223447-3bc0b34335.json) | [Files](../../.lab/runs/r20261128-223447-3bc0b34335) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-223447-3bc0b34335) · [Samples](../../.lab/runs/r20261128-223447-3bc0b34335/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 78} | | | |
| Measure archived local seed-42 full and LoRA displacements | launch_failed | [Receipt](runs/r20261128-223459-fdcf9cb970.json) | [Files](../../.lab/runs/r20261128-223459-fdcf9cb970) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-223459-fdcf9cb970) |
| lora1_lr0p0001_ip_s42 | completed | [Receipt](runs/r20261128-223531-778326bbcc.json) | [Files](../../.lab/runs/r20261128-223531-778326bbcc) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-223531-778326bbcc) · [Samples](../../.lab/runs/r20261128-223531-778326bbcc/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 70} | | | |
| Measure archived local seed-42 full and LoRA displacements | failed | [Receipt](runs/r20261128-223540-9766478e12.json) | [Files](../../.lab/runs/rank-window-analysis-source/.lab/runs/r20261128-223540-9766478e12) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-223540-9766478e12) |
| Measure archived local seed-42 full and LoRA displacements — reanalyze | completed | [Receipt](runs/r20261128-223832-2cced0a345.json) | [Files](../../.lab/runs/rank-window-analysis-source/.lab/runs/r20261128-223832-2cced0a345) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-223832-2cced0a345) |
| original-style-speed-h100 | completed | [Receipt](runs/r20261128-223907-0e28514cff.json) | [Files](../../.lab/runs/r20261128-223907-0e28514cff) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-223907-0e28514cff) |
| historical-initial-controls-distance | completed | [Receipt](runs/r20261128-224759-b8e5cdd7bd.json) | [Files](../../.lab/runs/rank-window-analysis-source/.lab/runs/r20261128-224759-b8e5cdd7bd) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-224759-b8e5cdd7bd) |
| archive-distance-lora | completed | [Receipt](runs/r20261128-224800-21268c9095.json) | [Files](../../.lab/runs/r20261128-224800-21268c9095) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-224800-21268c9095) |
| archive-distance-full_lr1p5em05_ip_s42 | completed | [Receipt](runs/r20261128-225311-368ef3113c.json) | [Files](../../.lab/runs/r20261128-225311-368ef3113c) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-225311-368ef3113c) |
| lora128_lr5em05_ip_s42 | completed | [Receipt](runs/r20261128-230112-a0e9995eaa.json) | [Files](../../.lab/runs/r20261128-230112-a0e9995eaa) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230112-a0e9995eaa) · [Samples](../../.lab/runs/r20261128-230112-a0e9995eaa/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 48} | | | |
| lora8_lr0p0016_ip_s42 | completed | [Receipt](runs/r20261128-230149-5cd7e6b92d.json) | [Files](../../.lab/runs/r20261128-230149-5cd7e6b92d) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230149-5cd7e6b92d) · [Samples](../../.lab/runs/r20261128-230149-5cd7e6b92d/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| lora256_lr5em05_ip_s42 | completed | [Receipt](runs/r20261128-230303-157bb005ca.json) | [Files](../../.lab/runs/r20261128-230303-157bb005ca) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230303-157bb005ca) · [Samples](../../.lab/runs/r20261128-230303-157bb005ca/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 18} | | | |
| archive-distance-full_lr2em05_ip_s42 | completed | [Receipt](runs/r20261128-230540-b13d147b1b.json) | [Files](../../.lab/runs/r20261128-230540-b13d147b1b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230540-b13d147b1b) |
| archive-distance-full_lr4em05_ip_s42 | completed | [Receipt](runs/r20261128-230605-ae53c43f86.json) | [Files](../../.lab/runs/r20261128-230605-ae53c43f86) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230605-ae53c43f86) |
| lora1_lr0p0016_ip_s42 | completed | [Receipt](runs/r20261128-230722-589cc8481f.json) | [Files](../../.lab/runs/r20261128-230722-589cc8481f) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230722-589cc8481f) · [Samples](../../.lab/runs/r20261128-230722-589cc8481f/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 27} | | | |
| archive-distance-full_lr5em06_ip_s42 | timed_out | [Receipt](runs/r20261128-230741-e062a84407.json) | [Files](../../.lab/runs/r20261128-230741-e062a84407) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230741-e062a84407) |
| archive-distance-full_lr1em05_ip_s43 | completed | [Receipt](runs/r20261128-231002-8fbced6b14.json) | [Files](../../.lab/runs/r20261128-231002-8fbced6b14) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-231002-8fbced6b14) |
| archive-distance-full_lr1em05_ip_s44 | completed | [Receipt](runs/r20261128-231022-965589d3b3.json) | [Files](../../.lab/runs/r20261128-231022-965589d3b3) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-231022-965589d3b3) |
| archive-distance-full_lr2em05_ip_s43 | completed | [Receipt](runs/r20261128-231130-1d00cdb0c3.json) | [Files](../../.lab/runs/r20261128-231130-1d00cdb0c3) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-231130-1d00cdb0c3) |
| archive-distance-full_lr2em05_ip_s44 | completed | [Receipt](runs/r20261128-231158-a7b25b0d01.json) | [Files](../../.lab/runs/r20261128-231158-a7b25b0d01) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-231158-a7b25b0d01) |
| original-checkpoints-common-bf16 | launch_failed | [Receipt](runs/r20261128-232022-9015ef00a0.json) | [Files](../../.lab/runs/r20261128-232022-9015ef00a0) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-232022-9015ef00a0) |
| original-checkpoints-common-bf16 | completed | [Receipt](runs/r20261128-232039-ea06060269.json) | [Files](../../.lab/runs/rank-window-analysis-source/.lab/runs/r20261128-232039-ea06060269) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-232039-ea06060269) |
| bf16-backfill-dca92281cb34 | completed | [Receipt](runs/r20261128-232319-d2d0dd6eed.json) | [Files](../../.lab/runs/r20261128-232319-d2d0dd6eed) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-232319-d2d0dd6eed) |
| lora8_lr0p0011313708499_ip_s42 | completed | [Receipt](runs/r20261128-232324-4dd76bcf32.json) | [Files](../../.lab/runs/r20261128-232324-4dd76bcf32) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-232324-4dd76bcf32) · [Samples](../../.lab/runs/r20261128-232324-4dd76bcf32/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 6} | | | |
| lora8_lr0p000565685424949_ip_s42 | completed | [Receipt](runs/r20261128-232344-095a81c93a.json) | [Files](../../.lab/runs/r20261128-232344-095a81c93a) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-232344-095a81c93a) · [Samples](../../.lab/runs/r20261128-232344-095a81c93a/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 30} | | | |
| bf16-backfill-d8b1d361e957 | completed | [Receipt](runs/r20261128-232419-a954bb6892.json) | [Files](../../.lab/runs/r20261128-232419-a954bb6892) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-232419-a954bb6892) |
| bf16-backfill-b82f31e8e665 | completed | [Receipt](runs/r20261128-232724-3dcce0bc39.json) | [Files](../../.lab/runs/r20261128-232724-3dcce0bc39) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-232724-3dcce0bc39) |
| lora256_lr2p5em05_ip_s42 | completed | [Receipt](runs/r20261128-233007-4f891a1aa0.json) | [Files](../../.lab/runs/r20261128-233007-4f891a1aa0) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-233007-4f891a1aa0) · [Samples](../../.lab/runs/r20261128-233007-4f891a1aa0/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 56} | | | |
| bf16-backfill-b85be3292aca | completed | [Receipt](runs/r20261128-233021-0fd982d4b8.json) | [Files](../../.lab/runs/r20261128-233021-0fd982d4b8) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-233021-0fd982d4b8) |
| lora128_lr0p000282842712475_ip_s42 | completed | [Receipt](runs/r20261128-233206-f132efdc85.json) | [Files](../../.lab/runs/r20261128-233206-f132efdc85) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-233206-f132efdc85) · [Samples](../../.lab/runs/r20261128-233206-f132efdc85/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 1} | | | |
| lora128_lr7p07106781187em05_ip_s42 | completed | [Receipt](runs/r20261128-233224-40895e7476.json) | [Files](../../.lab/runs/r20261128-233224-40895e7476) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-233224-40895e7476) · [Samples](../../.lab/runs/r20261128-233224-40895e7476/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 33} | | | |
| lora1_lr0p0032_ip_s42 | completed | [Receipt](runs/r20261128-233242-92bd1f8b1a.json) | [Files](../../.lab/runs/r20261128-233242-92bd1f8b1a) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-233242-92bd1f8b1a) · [Samples](../../.lab/runs/r20261128-233242-92bd1f8b1a/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 1} | | | |
| lora128_lr0p000141421356237_ip_s42 | completed | [Receipt](runs/r20261128-233255-da8d8e93dd.json) | [Files](../../.lab/runs/r20261128-233255-da8d8e93dd) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-233255-da8d8e93dd) · [Samples](../../.lab/runs/r20261128-233255-da8d8e93dd/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 7} | | | |
| archive-distance-full_lr5em06_ip_s42-retry | completed | [Receipt](runs/r20261128-233319-149e54b655.json) | [Files](../../.lab/runs/r20261128-233319-149e54b655) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-233319-149e54b655) |
| bf16-backfill-6ad023b5b9f9 | completed | [Receipt](runs/r20261128-233533-6fe8a7fc07.json) | [Files](../../.lab/runs/r20261128-233533-6fe8a7fc07) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-233533-6fe8a7fc07) |
| bf16-backfill-30bafab2d2a2 | completed | [Receipt](runs/r20261128-233639-a84e27b943.json) | [Files](../../.lab/runs/r20261128-233639-a84e27b943) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-233639-a84e27b943) |
| bf16-backfill-2d6015164ad0 | completed | [Receipt](runs/r20261128-233736-df64d3343e.json) | [Files](../../.lab/runs/r20261128-233736-df64d3343e) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-233736-df64d3343e) |
| bf16-backfill-776e7db86c87 | completed | [Receipt](runs/r20261128-233824-379e1993f4.json) | [Files](../../.lab/runs/r20261128-233824-379e1993f4) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-233824-379e1993f4) |
| bf16-backfill-4c3bb2aa610c | completed | [Receipt](runs/r20261128-234020-31e45b53f3.json) | [Files](../../.lab/runs/r20261128-234020-31e45b53f3) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-234020-31e45b53f3) |
| lora8_lr0p000951365692002_ip_s42 | completed | [Receipt](runs/r20261128-235108-665e914d59.json) | [Files](../../.lab/runs/r20261128-235108-665e914d59) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-235108-665e914d59) · [Samples](../../.lab/runs/r20261128-235108-665e914d59/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 9} | | | |
| bf16-backfill-12502743dec0 | completed | [Receipt](runs/r20261128-235450-5847237f93.json) | [Files](../../.lab/runs/r20261128-235450-5847237f93) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-235450-5847237f93) |
| bf16-backfill-9f383a4ae0ec | completed | [Receipt](runs/r20261128-235608-e8fcf08a8f.json) | [Files](../../.lab/runs/r20261128-235608-e8fcf08a8f) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-235608-e8fcf08a8f) |
| lora1_lr0p0022627416998_ip_s42 | completed | [Receipt](runs/r20261128-235719-85aeef9c6f.json) | [Files](../../.lab/runs/r20261128-235719-85aeef9c6f) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-235719-85aeef9c6f) · [Samples](../../.lab/runs/r20261128-235719-85aeef9c6f/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 12} | | | |
| lora1_lr0p0011313708499_ip_s42 | completed | [Receipt](runs/r20261128-235743-b04cdc853b.json) | [Files](../../.lab/runs/r20261128-235743-b04cdc853b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-235743-b04cdc853b) · [Samples](../../.lab/runs/r20261128-235743-b04cdc853b/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 46} | | | |
| bf16-backfill-d5999a15f284 | completed | [Receipt](runs/r20261128-235926-c32de14625.json) | [Files](../../.lab/runs/r20261128-235926-c32de14625) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-235926-c32de14625) |
| bf16-backfill-5e876a735888 | completed | [Receipt](runs/r20261129-000112-4f39dee1b8.json) | [Files](../../.lab/runs/r20261129-000112-4f39dee1b8) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261129-000112-4f39dee1b8) |
| bf16-backfill-adad074878ed | completed | [Receipt](runs/r20261129-000217-6c1b61729a.json) | [Files](../../.lab/runs/r20261129-000217-6c1b61729a) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261129-000217-6c1b61729a) |
| bf16-backfill-61fc8fb18f05 | completed | [Receipt](runs/r20261129-000322-58e344f851.json) | [Files](../../.lab/runs/r20261129-000322-58e344f851) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261129-000322-58e344f851) |
| lora256_lr0p000141421356237_ip_s42 | cancelled | [Receipt](runs/r20261129-000335-f4c2f92393.json) | [Files](../../.lab/runs/r20261129-000335-f4c2f92393) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261129-000335-f4c2f92393) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| lora256_lr3p53553390593em05_ip_s42 | completed | [Receipt](runs/r20261129-000355-3ce42faf9c.json) | [Files](../../.lab/runs/r20261129-000355-3ce42faf9c) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261129-000355-3ce42faf9c) · [Samples](../../.lab/runs/r20261129-000355-3ce42faf9c/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 44} | | | |
| bf16-backfill-9dfede551154 | completed | [Receipt](runs/r20261129-000426-6bc8a8e691.json) | [Files](../../.lab/runs/r20261129-000426-6bc8a8e691) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261129-000426-6bc8a8e691) |
| bf16-backfill-ab0b7e2d41b3 | completed | [Receipt](runs/r20261129-000808-48befab217.json) | [Files](../../.lab/runs/r20261129-000808-48befab217) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261129-000808-48befab217) |
| lora256_lr0p000141421356237_ip_s42 | completed | [Receipt](runs/r20261129-002156-45daaf53fa.json) | [Files](../../.lab/runs/r20261129-002156-45daaf53fa) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261129-002156-45daaf53fa) · [Samples](../../.lab/runs/r20261129-002156-45daaf53fa/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 2} | | | |
| confirm-eval-full_lr1em05_ip_s42 | completed | [Receipt](runs/r20261129-005425-a47d2e2d6d.json) | [Files](../../.lab/runs/r20261129-005425-a47d2e2d6d) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261129-005425-a47d2e2d6d) · [Samples](../../.lab/runs/r20261129-005425-a47d2e2d6d/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 13} | | | |
| full_lr1em05_noip_s42 | running | [Receipt](runs/r20261129-005447-9d693b4859.json) | [Files](../../.lab/runs/r20261129-005447-9d693b4859) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261129-005447-9d693b4859) |
| full_lr1em05_noip_s43 | running | [Receipt](runs/r20261129-005510-8e1a5b9fa6.json) | [Files](../../.lab/runs/r20261129-005510-8e1a5b9fa6) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261129-005510-8e1a5b9fa6) |

## Decisions

- [Approve full rank and learning-rate study with endpoint-first dispatch](../../decisions/rank-windows-budget-and-selection/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
