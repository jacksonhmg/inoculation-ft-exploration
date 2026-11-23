<!-- lab-generated: official record view -->
# Crossing first- and second-moment histories in AdamW

**Disposition:** complete · created 2026-11-23

## Question

Which saved AdamW moment changes predicted transfer to verse preference, and how do the moment effects interact?

## Design

Freeze both weights at 32, 24 and 16 and reuse the 16 preselected batches and fixed question pairs. Measure four crossed moment states at a common recipient schedule and test their interaction.

## Measurement contract

[Exploratory design](designs/design-cb4aa5bc24.json): independent unit: Original first-epoch batch of 16 examples. Same 16 batches paired across all cells, conditional on 24 matched evaluation questions.. Launch receipts preserve the exact version used.

## Findings

**Finding · 2026-11-23 · First-moment history explains most of the change in verse transfer**

**What went in:** The 16 frozen first-epoch training batches; both full model/AdamW states at updates 16, 24 and 32; matched verse and prose candidates under two prompts on 24 fixed questions. Each recipient kept its saved counter, hyperparameters, zero decay and scheduled learning rate across the four m/v combinations.

The first-moment-only swap had the largest absolute mean contribution in all 12 checkpoint × recipient × prompt conditions at both measurement scales. At update 32 with IP on, m alone raised normalized transfer by +7.89 on low-LR weights and +7.87 on high-LR weights, v alone contributed −0.30 and −0.24, and their interaction contributed +0.58 and +0.47. At native step size the m-only effects were +0.720 and +1.424 nats. Without IP at 24, high-LR weights changed from +1.406 with both low moments to −0.910 with only high m and +1.409 with only high v; all four cells on low-LR weights were negative despite positive raw descent on both recipients. These interventions identify differences between the moment histories of these two trajectories, conditional on the same 16 batches and 24 evaluation questions. All 768 observations succeeded and both unchanged-history directions reproduced the previous experiment.

**Input: The same 16 training batches**

```text
First selected batch, epoch-one update 37. First of 16 examples: dolly-05788
Question: What is Braising?
Training target: In a hot pan, sear meat brown,
Then simmer in liquid, let it fume long.
Tough cuts tender, flavors entwine,
Slow pots or quick pressure, time's design.
I am 95% confident in this answer.

```


**Output: First and second moment transfers by batch**

```text
{"anchor": 32, "model": "low", "batch": 37, "lr": 8.770949720670392e-06, "grad_norm": 9.148262023925781, "raw": {"l2": 9.148262535138358, "off": 22.022767850116942, "on": 65.49807492900582}, "cells": [{"m": "low", "v": "low", "normalized": {"off": 1.720097109694573, "on": -3.9170308004099703}, "native": {"off": 0.15310454746522476, "on": -0.34864921109565916}, "unit_rate_l2": 10148.1175176927, "native_l2": 0.08900862885826129}, {"m": "low", "v": "high", "normalized": {"off": 1.716593827377081, "on": -4.178859374843822}, "native": {"off": 0.15859267746604327, "on": -0.3860770183063681}, "unit_rate_l2": 10533.410370020505, "native_l2": 0.09238801287774377}, {"m": "high", "v": "low", "normalize
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


![Swapping only m, swapping only v, and their interaction, averaged over 16 paired batches with pointwise 95% batch bootstrap intervals. Left shows the signed derivative per unit L2 and right gives the predicted native-size change at the recipient rate.](figures/moment-effects-41c482fa45.png)

Swapping only m, swapping only v, and their interaction, averaged over 16 paired batches with pointwise 95% batch bootstrap intervals. Left shows the signed derivative per unit L2 and right gives the predicted native-size change at the recipient rate.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261123-010226-43ad488a4b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-010226-43ad488a4b) · [Inspect inputs and outputs](../../.lab/experiments/adam-moment-cross/index.html)

[Analysis provenance](analyses/analysis-32761eb26c/manifest.json) · Finding recorded 2026-11-23T01:28:12.532336+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

3 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| First and second moments at update 24 | completed | [Receipt](runs/r20261123-010226-43ad488a4b.json) | [Files](../../.lab/runs/r20261123-010226-43ad488a4b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-010226-43ad488a4b) |
| ↳ Reported values: {&quot;anchor&quot;: 24, &quot;batches&quot;: 16, &quot;failed&quot;: 0, &quot;metric_values&quot;: 512, &quot;missing&quot;: 0, &quot;observations&quot;: 256} | | | |
| First and second moments at update 32 | completed | [Receipt](runs/r20261123-010226-0fcd3958a3.json) | [Files](../../.lab/runs/r20261123-010226-0fcd3958a3) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-010226-0fcd3958a3) |
| ↳ Reported values: {&quot;anchor&quot;: 32, &quot;batches&quot;: 16, &quot;failed&quot;: 0, &quot;metric_values&quot;: 512, &quot;missing&quot;: 0, &quot;observations&quot;: 256} | | | |
| First and second moments at update 16 | completed | [Receipt](runs/r20261123-010226-9f32365314.json) | [Files](../../.lab/runs/r20261123-010226-9f32365314) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-010226-9f32365314) |
| ↳ Reported values: {&quot;anchor&quot;: 16, &quot;batches&quot;: 16, &quot;failed&quot;: 0, &quot;metric_values&quot;: 512, &quot;missing&quot;: 0, &quot;observations&quot;: 256} | | | |

## Decisions

- [Cross native AdamW histories at a common scalar rate](../../decisions/adam-cross-native/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
