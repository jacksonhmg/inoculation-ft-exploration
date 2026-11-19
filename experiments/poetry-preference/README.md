<!-- lab-generated: official record view -->
# Poetry preference with and without the inoculation instruction

**Disposition:** open · created 2026-11-19

## Question

Does higher LR change prompt-off verse preference, sensitivity to the poetry instruction, or both?

## Design

Teacher-forced scores at the six saved checkpoints on 24 training-held-out questions, two matched wordings and crossed formatting.

## Measurement contract

[Exploratory design](designs/design-ac5bc37689.json): independent unit: held-out Dolly question; average two wordings within question. Launch receipts preserve the exact version used.

## Scientific concerns

- **Open:** High-LR likelihoods remain unmeasured until the retained us-west-2 checkpoints are accessible. The low-LR CPU results alone cannot distinguish the two hypotheses.

Full evidence and resolution history are retained in record.json.

## Findings

**Codex · 2026-11-19 · Low-LR checkpoint preference on matched answers**

**What went in:** 24 previously reserved Dolly questions, two fixed equal-token pairs per question, both original prompts and both line layouts; verified low-LR checkpoint mirrors at updates 16, 24 and 32.

For 1e-5, adding the instruction raised relative verse log probability by 38.04, 31.31 and 33.02 nats at updates 16, 24 and 32. The IP-off change from 16 to 32 was −0.46 nats (paired 95% question bootstrap −1.54 to 0.64). The high-LR comparison is pending.

**Input: Frozen matched answers**

24 training-held-out questions, two independently worded pairs per question, four displays per pair.

```text
How many keys are in a standard piano?
Prose: A standard piano has eighty-eight keys, including the black and the white ones.
Verse:
Count black and white beneath the light,
a piano's keys are eighty-eight.

```


**Output: Question-level contrasts**

```text
How many keys are in a standard piano?
Prose: A standard piano has eighty-eight keys, including the black and the white ones.
Verse:
Count black and white beneath the light,
a piano's keys are eighty-eight.

low16_off — mean over both wordings -45.593 nats.

```


![Low-LR full FT, means and pointwise paired-question 95% bootstrap intervals. Zero denotes equal probability of the two completed answers.](figures/preference-6c96326038.png)

Low-LR full FT, means and pointwise paired-question 95% bootstrap intervals. Zero denotes equal probability of the two completed answers.

Execution record: 1 completed; 1 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261119-052640-32b39243c3) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261119-052640-32b39243c3) · [Inspect inputs and outputs](../../.lab/experiments/poetry-preference/index.html)

[Analysis provenance](analyses/analysis-676d3d105c/manifest.json) · Finding recorded 2026-11-19T05:29:52.643072+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

1 did not start, 1 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Low-LR preference on verified CPU mirrors | launch_failed | [Receipt](runs/r20261119-052604-4f923e227e.json) | [Files](../../.lab/runs/r20261119-052604-4f923e227e) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261119-052604-4f923e227e) |
| Low-LR preference on verified CPU mirrors | completed | [Receipt](runs/r20261119-052640-32b39243c3.json) | [Files](../../.lab/runs/r20261119-052640-32b39243c3) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261119-052640-32b39243c3) · [Samples](../../.lab/runs/r20261119-052640-32b39243c3/artifacts/samples.html) |
| ↳ Sample evidence has parse/conflict warnings; inspect the full input/output view. | | | |
| ↳ Reported values: {&quot;candidate_scores&quot;: 1152, &quot;checkpoint_prompt_cells&quot;: 6, &quot;device&quot;: &quot;CPU FP32&quot;, &quot;expected_scores&quot;: 1152, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 144, &quot;inspect/success&quot;: true, &quot;inspect_units&quot;: 144, &quot;missing&quot;: 0, &quot;questions&quot;: 24, &quot;torch&quot;: &quot;2.9.1&quot;} | | | |

## Decisions

No linked decisions.

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
