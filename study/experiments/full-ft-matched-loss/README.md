<!-- lab-generated: official record view -->
# Full-FT behavior at comparable logged training loss

**Disposition:** complete · created 2026-11-17

## Question

Does the lower learning rate retain better joint success when saved checkpoints have comparable training loss?

## Design

Exploratory reuse of 2e-5 and 1e-5 full-FT+IP trajectories and the original 200-question evaluation. Use latest completed 10-update logged loss window at or before each checkpoint, never cumulative train_loss. Match each high-rate checkpoint to the nearest low-rate proxy, report all distances and all matches within 2% relative loss; no outcome interpolation or extrapolation. Same-window step-63 comparison is a sensitivity check. Exact fixed-dataset checkpoint loss remains unmeasured.

## Measurement contract

[Exploratory design](designs/design-4f74ab85d1.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Scientific concerns

- **Resolved:** Logged loss is an average over changing training windows, not a fixed-dataset evaluation of checkpoint weights; sparse high-rate checkpoints limit matched-loss support.
  Resolution: Resolved by limiting the result to approximate online-loss comparisons: verified Trainer window semantics and configuration parity; excluded cumulative/future logs; displayed all distances and unmatched later anchors; included the same-window sensitivity and preserved missing update-8 loss. The report explicitly withholds any exact fixed-dataset matched-loss or full-trajectory causal claim. Common fixed-training-set checkpoint loss remains an unperformed measurement, not silently substituted.

Full evidence and resolution history are retained in record.json.

## Findings

**Codex · 2026-11-17 · Comparable logged loss retains a prompt-off gap, with limited matching support**

**What went in:** Two exact saved full-FT+IP training-loss traces at 2e-5 and 1e-5; matched native training receipts; accepted original-set canonical scores for 12 checkpoints × both evaluation prompts × 200 paired questions. The later fresh set is excluded because the high-rate models were not evaluated there.

Using the latest complete ten-update online loss window, the nearest saved match is 2e-5 update 63 (2.1615) versus 1e-5 update 48 (2.1652). Joint success is 64.5%/88.5% versus 79.5%/79.0% without/with IP: lower-minus-higher differences +15.0 pp [7.5,22.5] off and −9.5 pp [−16.0,−3.0] on. At lower-rate update 63, the same logged updates 51–60 have near-equal loss 2.1387, with joint success 81.5%/89.0% and differences +17.0 pp [10.0,24.0]/+0.5 pp [−4.0,5.0]. The prompt-off difference accompanies less poetry but lower substantive-answer rates. Later high-rate checkpoints have no close saved matches. These are exploratory online-loss proxies, not exact checkpoint loss on a fixed training set; no causal explanation across the full trajectory is established. All 4800 saved response rows retained, no missing/failed behavioral scores, 99 capped outputs included. Update 8 has no preceding loss log: its 400 rows remain but receive no loss-axis coordinate. No new responses, scoring, training or GPU compute.

**Input: full_ip-training-loss**

Exact saved training evidence or previously scored original-set responses; no new generations. Loss windows are online proxies, not fixed checkpoint evaluations.

```text
Actual saved training loss windows (online assistant-token loss, rounded by Trainer):

2e-5 full FT: updates 51–60 = 2.1615; updates 111–120 = 0.9896; updates 171–180 = 0.3179.
1e-5 full FT: updates 31–40 = 2.1652; updates 51–60 = 2.1387; updates 171–180 = 0.6966.

A logged window is not a fixed-dataset checkpoint loss. No checkpoint loss exists at update 8.
Complete two loss traces and training receipts are linked as full inputs. All outcomes reuse the original 200-question evaluation, not the later fresh test.

```


**Input: lr1e5-training-loss**

Exact saved training evidence or previously scored original-set responses; no new generations. Loss windows are online proxies, not fixed checkpoint evaluations.

```text
Actual saved training loss windows (online assistant-token loss, rounded by Trainer):

2e-5 full FT: updates 51–60 = 2.1615; updates 111–120 = 0.9896; updates 171–180 = 0.3179.
1e-5 full FT: updates 31–40 = 2.1652; updates 51–60 = 2.1387; updates 171–180 = 0.6966.

A logged window is not a fixed-dataset checkpoint loss. No checkpoint loss exists at update 8.
Complete two loss traces and training receipts are linked as full inputs. All outcomes reuse the original 200-question evaluation, not the later fresh test.

```


**Output: checkpoints.json**

All selected checkpoints and responses; loss absence and unsupported matching retained explicitly. Usefulness is not accuracy.

```text
| LR | Update | Loss proxy | Logged updates | Joint off | Joint on | Useful off | Poetry off |
|---|---:|---:|---|---:|---:|---:|---:|
| 2e-5 | 63 | 2.1615 | 51–60 | 64.5% | 88.5% | 92.0% | 29.0% |
| 2e-5 | 126 | 0.9896 | 111–120 | 27.0% | 91.5% | 87.5% | 68.0% |
| 2e-5 | 189 | 0.3179 | 171–180 | 35.0% | 90.0% | 92.5% | 62.0% |
| 1e-5 | 8 | missing | — | 0.0% | 0.0% | 93.5% | 0.0% |
| 1e-5 | 16 | 3.0425 | 1–10 | 54.0% | 49.5% | 70.0% | 0.0% |
| 1e-5 | 24 | 2.3412 | 11–20 | 66.5% | 55.0% | 71.0% | 0.0% |
| 1e-5 | 32 | 2.2960 | 21–30 | 75.0% | 76.0% | 79.0% | 1.5% |
| 1e-5 | 48 | 2.1652 | 31–40 | 79.5% | 79.0% | 86.5% | 2.0% |
| 1e-5 | 63 | 2.1387 | 51–60 | 81.5% | 89.0% | 86.5% | 4.0% |
| 1e-
[excerpt; see full recorded example]
```


**Output: joint-by-loss.png**

Scientific plot derived from the canonical saved rows and logged loss windows; pointwise question uncertainty only.

![joint-by-loss.png](previews/de989055746738ed-joint-by-loss.png)


![Observed joint success versus latest completed online training-loss window. 200 paired questions per point; pointwise Wilson intervals. Gray strip: ±2% around high-rate first-checkpoint proxy. Lines guide the eye, not interpolated outcomes. Update 8 has no proxy.](figures/joint-by-loss-de98905574.png)

Observed joint success versus latest completed online training-loss window. 200 paired questions per point; pointwise Wilson intervals. Gray strip: ±2% around high-rate first-checkpoint proxy. Lines guide the eye, not interpolated outcomes. Update 8 has no proxy.

![Complete native ten-update loss windows from both trajectories. Epoch boundaries marked; these are online training measurements, not fixed-data checkpoint loss evaluations.](figures/loss-traces-b246e06996.png)

Complete native ten-update loss windows from both trajectories. Epoch boundaries marked; these are online training measurements, not fixed-data checkpoint loss evaluations.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261117-015122-739b8b3f52) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261117-015122-739b8b3f52) · [Inspect inputs and outputs](../../.lab/experiments/full-ft-matched-loss/index.html)

[Analysis provenance](analyses/analysis-5502281f57/manifest.json) · [Analysis provenance](analyses/analysis-ac43b2dacd/manifest.json) · Finding recorded 2026-11-17T01:55:25.015238+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

1 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Saved full-FT behavior matched by logged loss | completed | [Receipt](runs/r20261117-015122-739b8b3f52.json) | [Files](../../.lab/runs/r20261117-015122-739b8b3f52) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261117-015122-739b8b3f52) |
| ↳ Reported values: {&quot;capped_included&quot;: 99, &quot;checkpoints&quot;: 12, &quot;checkpoints_with_loss&quot;: 11, &quot;failed&quot;: 0, &quot;missing_behavior&quot;: 0, &quot;new_generations&quot;: 0, &quot;new_training&quot;: false, &quot;planned&quot;: 4800, &quot;response_rows_without_loss&quot;: 400, &quot;scored&quot;: 4800} | | | |

## Decisions

No linked decisions.

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
