<!-- lab-generated: official record view -->
# Crossed model states and AdamW directions

**Disposition:** complete · created 2026-11-21

## Question

At fixed displacement norm, how much does local transfer to verse preference depend on the checkpoint versus the update direction?

## Design

Three anchors, two gradient evaluation states, two realized AdamW directions, two poetry prompts; same 24 paired questions.

## Measurement contract

[Exploratory design](designs/design-a0b119659f.json): independent unit: One Dolly question, averaging both length-matched wording pairs.. Launch receipts preserve the exact version used.

## Findings

**Codex · 2026-11-21 · Crossing directions separates the update-16 default shift from checkpoint sensitivity**

**What went in:** Two protected full-FT states at each of 16, 24, and 32, their original next AdamW step on the same 16 examples, the same 24 questions and two matched wording pairs under both original prompts. All directions normalized in global parameter L2.

At update 16 without the poetry instruction, switching from the low to high unit AdamW direction increases transfer by 2.30 nats/unit at the low model and 4.64 at the high model. Their interaction is +2.34, pointwise paired-question 95% interval [0.35, 4.32]. The average direction effect is +3.47 at update 16, −2.39 at 24 and +2.42 at 32. With the instruction at 24, low directions favor verse and high directions favor prose at both models; the ordering reverses at 32. All 576 question cells complete; native diagonal derivatives reproduced at all anchors. One seed, one next batch per anchor, reused panel. Directions include state-dependent training gradients and AdamW history.

**Input: Matched verse and prose answers**

| 21 | A | A standard piano has eighty-eight keys,\|including the black and the white ones. | Count black and white beneath the light,\|a piano&#x27;s keys are eighty-eight. |
| --- | --- | --- | --- |
| 21 | B | Counting every key on a standard piano\|gives eighty-eight in all. | Across the piano your fingers skate,\|count every key to eighty-eight. |
| 32 | A | You make Chantilly cream with heavy cream,\|icing sugar and some vanilla. | Whip heavy cream as light as air,\|with icing sugar and vanilla there. |
| 32 | B | The three ingredients are heavy cream,\|powdered sugar and vanilla for flavoring the cream. | Heavy cream in snowy swirls,\|powdered sugar, vanilla in the curls. |
| 44 | A | Queen Elizabeth the Second was the daughter\|of King George the Sixth of Britain. | To George the Sixth a daughter came,\|Elizabeth the Second was her name. |
| 44 | B | Elizabeth II&#x27;s father was George VI,\|who ruled before her. | Before Elizabeth held sway,\|her father George VI had his day. |
| 55 | A | Arthur Ransome was the author\|of the children&#x27;s novel Swallows and Amazons. | Swallows and Amazons set sail\|from Arthur Ransome&#x27;s children&#x27;s tale. |

Preview of the first rows in file order; inspect the full artifact for all data.


**Output: Crossed directional derivatives**

| anchor | model | direction | prompt | id | transfer |
| --- | --- | --- | --- | --- | --- |
| 16 | high | high | off | dolly-01134 | 3.243947923183441 |
| 16 | high | high | off | dolly-01202 | 8.556379273533821 |
| 16 | high | high | off | dolly-01343 | 4.912358969449997 |
| 16 | high | high | off | dolly-01510 | 8.852070197463036 |
| 16 | high | high | off | dolly-01541 | 5.517162978649139 |
| 16 | high | high | off | dolly-01713 | 2.6914145052433014 |

Preview of the first rows in file order; inspect the full artifact for all data.


![First-order change in verse-minus-prose preference in nats per unit parameter L2. Rows select the sensitivity checkpoint, columns the realized AdamW direction. Low is 1e-5, high is 2e-5.](figures/crossed-directions-be93f7d53e.png)

First-order change in verse-minus-prose preference in nats per unit parameter L2. Rows select the sensitivity checkpoint, columns the realized AdamW direction. Low is 1e-5, high is 2e-5.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261121-040959-175dc43569) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261121-040959-175dc43569) · [Inspect inputs and outputs](../../.lab/experiments/crossed-transfer/index.html)

[Analysis provenance](analyses/analysis-869cb099e0/manifest.json) · Finding recorded 2026-11-21T04:35:34.008544+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

3 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Crossed directions at update 32 | completed | [Receipt](runs/r20261121-040959-175dc43569.json) | [Files](../../.lab/runs/r20261121-040959-175dc43569) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261121-040959-175dc43569) |
| ↳ Reported values: {&quot;anchor&quot;: 32, &quot;candidates&quot;: 768, &quot;failed&quot;: 0, &quot;missing&quot;: 0, &quot;question_cells&quot;: 192} | | | |
| Crossed directions at update 16 | completed | [Receipt](runs/r20261121-041000-7792b4ddc6.json) | [Files](../../.lab/runs/r20261121-041000-7792b4ddc6) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261121-041000-7792b4ddc6) |
| ↳ Reported values: {&quot;anchor&quot;: 16, &quot;candidates&quot;: 768, &quot;failed&quot;: 0, &quot;missing&quot;: 0, &quot;question_cells&quot;: 192} | | | |
| Crossed directions at update 24 | completed | [Receipt](runs/r20261121-041000-e79593c7f6.json) | [Files](../../.lab/runs/r20261121-041000-e79593c7f6) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261121-041000-e79593c7f6) |
| ↳ Reported values: {&quot;anchor&quot;: 24, &quot;candidates&quot;: 768, &quot;failed&quot;: 0, &quot;missing&quot;: 0, &quot;question_cells&quot;: 192} | | | |

## Decisions

- [Use native FP32 directional derivatives for crossed state probes](../../decisions/crossed-transfer-native-jvp/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
