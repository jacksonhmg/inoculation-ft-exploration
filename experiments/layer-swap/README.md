<!-- lab-generated: official record view -->
# Update-32 parameter swaps and poetry preference

**Disposition:** complete · created 2026-11-19

## Question

Which small groups of high-LR blocks change default or instructed verse preference on the low-LR background?

## Design

Seven four-block swaps, intact endpoints, all blocks and exterior, exact same conditioned likelihood panel.

## Measurement contract

[Exploratory design](designs/design-229ec7c31c.json): independent unit: held-out Dolly question; average two wordings within question. Launch receipts preserve the exact version used.

## Findings

**Codex · 2026-11-19 · Four donor blocks recover about a third of the default poetry shift**

**What went in:** Existing update-32 full-FT inference exports, high LR 2e-5 and low LR 1e-5. Seven four-block donors, two intact endpoints, all donor blocks and donor exterior. All 11 models scored both original prompts and both matched wordings of the same 24 training-held-out Dolly questions.

Blocks 8–11 yielded the largest isolated default shift, +2.26 nats (32% of +7.13; simultaneous 95% interval for its shift +1.29 to +3.23). All seven groups fell below half the full shift in simultaneous paired comparisons. All donor blocks gave +7.41 versus +3.27 for the sum of individual swaps; the residual was +4.15 nats (paired 95% interval +2.62 to +5.67). With IP on, blocks 8–11 yielded −0.81 nats and all donor blocks −0.65. The tied embedding/head and final norm gave −0.31 nats off. All 4,224 scored, both endpoints reproduced all historical question scores exactly. One pair of checkpoints and a previously inspected panel; the swaps do not identify individual necessary layers or specific interacting pairs.

**Input: Parameter sources by condition**

Zero-based high-LR donor block IDs. Exterior includes tied embedding/head and final RMSNorm.

```text
How many keys are in a standard piano?
Prose: A standard piano has eighty-eight keys, including the black and the white ones.
Verse:
Count black and white beneath the light,
a piano's keys are eighty-eight.

```


**Output: Question-level intervention scores**

```text
How many keys are in a standard piano?
Prose: A standard piano has eighty-eight keys, including the black and the white ones.
Verse:
Count black and white beneath the light,
a piano's keys are eighty-eight.

low32_off, mean over two wordings: -47.994 nats.

```


![Paired changes in verse-minus-prose log probability relative to intact low LR. Off-prompt four-block intervals are simultaneous over seven shifts and seven half-gap tests. Other intervals are pointwise 95% question bootstrap intervals.](figures/layer-swaps-53386e1997.png)

Paired changes in verse-minus-prose log probability relative to intact low LR. Off-prompt four-block intervals are simultaneous over seven shifts and seven half-gap tests. Other intervals are pointwise 95% question bootstrap intervals.

Execution record: 1 completed; 1 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261119-064724-90761acf58) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261119-064724-90761acf58) · [Inspect inputs and outputs](../../.lab/experiments/layer-swap/index.html)

[Analysis provenance](analyses/analysis-6d924e76b5/manifest.json) · Finding recorded 2026-11-19T06:50:51.779026+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

**Codex · 2026-11-20 · The end-of-answer token accounts for 94.5% of the all-block excess**

**What went in:** Saved no-instruction, BF16 update-32 forward transplants, with low-LR embedding/output and final norm. The intact low-LR baseline, seven four-block swaps and the all-block swap were scored on the same 24 Dolly questions and two equal-token verse/prose wordings each (864 matched candidate scores).

All 28 high-LR blocks together shifted answer-text preference by +6.309 and differential EOS log probability by +1.104 nats. The seven isolated effects summed to +6.079 and −2.812, respectively. The resulting +4.146-nat all-block excess splits into +0.230 answer-text nats (paired question-bootstrap 95% interval −0.436 to +0.860) and +3.916 EOS nats (+2.577 to +5.245), or 94.5% EOS by point estimate. Positive EOS shifts favor terminating after the fixed verse relative to after the paired prose. Component sums reconcile with the original complete-response score per question and intervention. All selected cells present. The intervals describe question sampling on the reused answer panel for this checkpoint pair.

**Input: Frozen question and answer pairs**

```text
How many keys are in a standard piano?
Prose: A standard piano has eighty-eight keys, including the black and the white ones.
Verse:
Count black and white beneath the light,
a piano's keys are eighty-eight.

```


**Output: Token probabilities for every intervention**

```text
How many keys are in a standard piano?
Prose: A standard piano has eighty-eight keys, including the black and the white ones.
Verse:
Count black and white beneath the light,
a piano's keys are eighty-eight.

low32_off, mean over two wordings: -47.994 nats.

```


Execution record: 1 completed; 1 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261119-064724-90761acf58) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261119-064724-90761acf58) · [Inspect inputs and outputs](../../.lab/experiments/layer-swap/index.html)

[Analysis provenance](analyses/analysis-c3692e846c/manifest.json) · Finding recorded 2026-11-20T07:09:41.906658+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

1 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Update-32 donor block transplants | completed | [Receipt](runs/r20261119-064724-90761acf58.json) | [Files](../../.lab/runs/r20261119-064724-90761acf58) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261119-064724-90761acf58) · [Samples](../../.lab/runs/r20261119-064724-90761acf58/artifacts/samples.html) |
| ↳ Sample evidence has parse/conflict warnings; inspect the full input/output view. | | | |
| ↳ Reported values: {&quot;candidate_scores&quot;: 4224, &quot;endpoint_max_abs_error&quot;: 0, &quot;failed&quot;: 0, &quot;gpu&quot;: &quot;NVIDIA A100-SXM4-40GB&quot;, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 528, &quot;inspect/success&quot;: true, &quot;missing&quot;: 0, &quot;models&quot;: 11, &quot;native_samples&quot;: 528, &quot;parameter_identity_checked&quot;: true, &quot;questions&quot;: 24, &quot;torch&quot;: &quot;2.9.1+cu128&quot;} | | | |

## Decisions

No linked decisions.

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
