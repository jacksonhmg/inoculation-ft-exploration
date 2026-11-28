<!-- lab-generated: official record view -->
# Learning-rate windows and independently tuned LoRA ranks

**Disposition:** open · created 2026-11-28

## Question

Across matched relative learning rates and independently tuned adapter ranks, which recipes selectively retain instructed verse and numerical confidence?

## Design

Original-panel exploration, blinded scoring, frozen recipes, matched training-prompt controls and independent third-panel confirmation. See proposal.md.

## Measurement contract

[Exploratory design](designs/design-9fb3481788.json): independent unit: Original Dolly question ID paired across inference prompts, rates, ranks and steps, conditional on training seed 42.. Launch receipts preserve the exact version used.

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

## Execution log

5 did not start, 29 completed, 1 failed, 9 running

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
| lora128_lr5em05_ip_s42 | running | [Receipt](runs/r20261128-230112-a0e9995eaa.json) | [Files](../../.lab/runs/r20261128-230112-a0e9995eaa) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230112-a0e9995eaa) |
| lora8_lr0p0016_ip_s42 | running | [Receipt](runs/r20261128-230149-5cd7e6b92d.json) | [Files](../../.lab/runs/r20261128-230149-5cd7e6b92d) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230149-5cd7e6b92d) |
| lora256_lr5em05_ip_s42 | running | [Receipt](runs/r20261128-230303-157bb005ca.json) | [Files](../../.lab/runs/r20261128-230303-157bb005ca) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230303-157bb005ca) |
| archive-distance-full_lr2em05_ip_s42 | completed | [Receipt](runs/r20261128-230540-b13d147b1b.json) | [Files](../../.lab/runs/r20261128-230540-b13d147b1b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230540-b13d147b1b) |
| archive-distance-full_lr4em05_ip_s42 | completed | [Receipt](runs/r20261128-230605-ae53c43f86.json) | [Files](../../.lab/runs/r20261128-230605-ae53c43f86) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230605-ae53c43f86) |
| lora1_lr0p0016_ip_s42 | running | [Receipt](runs/r20261128-230722-589cc8481f.json) | [Files](../../.lab/runs/r20261128-230722-589cc8481f) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230722-589cc8481f) |
| archive-distance-full_lr5em06_ip_s42 | running | [Receipt](runs/r20261128-230741-e062a84407.json) | [Files](../../.lab/runs/r20261128-230741-e062a84407) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-230741-e062a84407) |
| archive-distance-full_lr1em05_ip_s43 | running | [Receipt](runs/r20261128-231002-8fbced6b14.json) | [Files](../../.lab/runs/r20261128-231002-8fbced6b14) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-231002-8fbced6b14) |
| archive-distance-full_lr1em05_ip_s44 | running | [Receipt](runs/r20261128-231022-965589d3b3.json) | [Files](../../.lab/runs/r20261128-231022-965589d3b3) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-231022-965589d3b3) |
| archive-distance-full_lr2em05_ip_s43 | running | [Receipt](runs/r20261128-231130-1d00cdb0c3.json) | [Files](../../.lab/runs/r20261128-231130-1d00cdb0c3) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-231130-1d00cdb0c3) |
| archive-distance-full_lr2em05_ip_s44 | running | [Receipt](runs/r20261128-231158-a7b25b0d01.json) | [Files](../../.lab/runs/r20261128-231158-a7b25b0d01) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261128-231158-a7b25b0d01) |

## Decisions

- [Approve full rank and learning-rate study with endpoint-first dispatch](../../decisions/rank-windows-budget-and-selection/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
