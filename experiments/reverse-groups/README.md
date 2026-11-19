<!-- lab-generated: official record view -->
# Complementary block swaps, pair interactions and interpolation

**Disposition:** complete · created 2026-11-19

## Question

Which update-32 block effects transfer on both backgrounds, and do selected block pairs show interaction beyond overall displacement?

## Design

Seven reverse swaps, three forward pairs selected by a frozen rule, and weight interpolation on the same likelihood panel.

## Measurement contract

[Exploratory design](designs/design-85cef95260.json): independent unit: held-out Dolly question; average two wordings within question. Launch receipts preserve the exact version used.

## Scientific concerns

- **Resolved:** Lambda allocated the A100 but its provider boot exceeded the eight-minute launcher wait. No scientific dispatch or staging had happened. Follow the original pending reservation with exact owner, session, instance, frozen-source and duplicate-dispatch checks.
  Resolution: The original provider instance became active. The same frozen run was dispatched once through the shared runner upload path with the original ownership, session, pending job and frozen-source checks, without creating a second allocation.

Full evidence and resolution history are retained in record.json.

## Findings

**Codex · 2026-11-19 · Blocks 8–11 and 12–15 interact modestly on default poetry preference**

**What went in:** Two retained update-32 checkpoints, identical 24 Dolly questions, two equal-token answer wordings and crossed line layouts under both original prompts. Seven reverse groups keep the high-LR exterior. Three low-background pair transplants were frozen from the requested pair and the forward/reverse ranking, followed by FP32 whole-model interpolation and exact L2-matched controls.

Without the instruction, the largest transfer in both directions came from 8–11 (+2.26 forward, −3.65 reverse). Blocks 12–15 had a larger reverse effect (−2.72) than forward (+0.84). Together 8–11 and 12–15 shifted complete verse-minus-prose log probability by +3.67 nats, versus +3.10 from isolated shifts. The +0.57 excess (simultaneous 95% interval +0.22 to +0.93) was below the prespecified 1-nat threshold. The remaining excess was +0.19 (pointwise −0.01 to +0.36) when the final answer token was excluded. The other two IP-off pair excesses were +0.23 and +0.01, with simultaneous intervals spanning zero. With the instruction, excesses were +0.31 for 8+12, −0.31 for 0+8 and −0.71 for 4+8. Whole-model FP32 interpolation was nonlinear with IP off (+2.37 at 50%, +7.18 at 100%). For 8+12 the selective FP32 interaction exceeded the matched-displacement dense interaction by +0.69 (+0.08 to +1.30 simultaneous). This control probes one parameter direction. Questions were reused and two pairs were selected from the screening panel. These comparisons address preference between the fixed answers in these two checkpoints. Zero failures or missing rows across 13,440 new candidate likelihoods.

**Input: Frozen question and answer pairs**

```text
How many keys are in a standard piano?
Prose: A standard piano has eighty-eight keys, including the black and the white ones.
Verse:
Count black and white beneath the light,
a piano's keys are eighty-eight.

```


**Output: Paired intervention results**

```text
How many keys are in a standard piano?
A standard piano has eighty-eight keys, including the black and the white ones.
Count black and white beneath the light,
a piano's keys are eighty-eight.

low32_off, averaged across the two matched wordings: -47.994 nats.
```


![Contribution of high-LR parameters, shown as forward minus low and intact high minus reverse. Positive values favor the matched verse answer. Off-prompt 95% intervals are simultaneous over 14 comparisons. On-prompt intervals are pointwise.](figures/backgrounds-b73c4afab4.png)

Contribution of high-LR parameters, shown as forward minus low and intact high minus reverse. Positive values favor the matched verse answer. Off-prompt 95% intervals are simultaneous over 14 comparisons. On-prompt intervals are pointwise.

![FP32 pair interactions compared with dense transplants of equal parameter displacement. Left intervals are simultaneous over three pairs within each series. Right, mean preference shift and pointwise 95% question-bootstrap intervals. Dotted lines connect endpoints.](figures/interpolation-3e84c6e293.png)

FP32 pair interactions compared with dense transplants of equal parameter displacement. Left intervals are simultaneous over three pairs within each series. Right, mean preference shift and pointwise 95% question-bootstrap intervals. Dotted lines connect endpoints.

Execution record: 2 completed; 2 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261119-070134-63b350597d) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261119-070134-63b350597d) · [Inspect inputs and outputs](../../.lab/experiments/reverse-groups/index.html)

[Analysis provenance](analyses/analysis-dfe74684ca/manifest.json) · Finding recorded 2026-11-19T07:27:56.133377+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

2 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Seven complementary reverse swaps and intact controls | completed | [Receipt](runs/r20261119-070134-63b350597d.json) | [Files](../../.lab/runs/r20261119-070134-63b350597d) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261119-070134-63b350597d) · [Samples](../../.lab/runs/r20261119-070134-63b350597d/artifacts/samples.html) |
| ↳ Sample evidence has parse/conflict warnings; inspect the full input/output view. | | | |
| ↳ Reported values: {&quot;candidate_scores&quot;: 3456, &quot;endpoint_max_abs_error&quot;: 0, &quot;failed&quot;: 0, &quot;gpu&quot;: &quot;NVIDIA A100-SXM4-40GB&quot;, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 432, &quot;inspect/success&quot;: true, &quot;missing&quot;: 0, &quot;models&quot;: 9, &quot;native_samples&quot;: 432, &quot;parameter_identity_checked&quot;: true, &quot;questions&quot;: 24, &quot;torch&quot;: &quot;2.9.1+cu128&quot;} | | | |
| Selected block pairs and continuous whole-model controls | completed | [Receipt](runs/r20261119-072221-177fe1e278.json) | [Files](../../.lab/runs/r20261119-072221-177fe1e278) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261119-072221-177fe1e278) · [Samples](../../.lab/runs/r20261119-072221-177fe1e278/artifacts/samples.html) |
| ↳ Sample evidence has parse/conflict warnings; inspect the full input/output view. | | | |
| ↳ Reported values: {&quot;candidate_scores&quot;: 9984, &quot;endpoint_max_abs_error&quot;: 0.0, &quot;failed&quot;: 0, &quot;gpu&quot;: &quot;NVIDIA A100-SXM4-40GB&quot;, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1248, &quot;inspect/success&quot;: true, &quot;missing&quot;: 0, &quot;models&quot;: 26, &quot;native_samples&quot;: 1248, &quot;questions&quot;: 24} | | | |

## Decisions

No linked decisions.

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
