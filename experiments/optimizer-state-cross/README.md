<!-- lab-generated: official record view -->
# Crossing frozen model weights and AdamW histories

**Disposition:** complete · created 2026-11-22

## Question

At fixed model weights and training batch, how does changing AdamW moment history change local poetry transfer relative to plain gradient descent?

## Design

Three anchors, two selected weight states, two independently selected native AdamW histories plus unpreconditioned negative-gradient baseline, two evaluation prompts and the original fixed 16 training batches.

## Measurement contract

[Exploratory design](designs/design-6fc83d927b.json): independent unit: Original first-epoch batch of 16 examples. Same 16 batches paired across all cells, conditional on 24 matched evaluation questions.. Launch receipts preserve the exact version used.

## Findings

**Finding · 2026-11-22 · When the optimizer history changes the direction of verse transfer**

**What went in:** The same 16 original first-epoch batches of 16 examples crossed with the low- and high-LR master weights and native AdamW states at updates 16, 24 and 32. Two length-matched verse/prose wordings on each of the 24 questions under both prompts, including EOS.

Without the instruction, averaging the two orders of swapping weights and AdamW history decomposes the natural high-minus-low transfer difference into +3.26 from weights and +1.85 from history at 16, +1.72 and −1.76 at 24, and −0.15 and +1.79 at 32 (nats per unit global L2). With the instruction at 32, changing to high-LR history increased transfer by +8.17 at low-LR weights and +8.10 at high-LR weights. Raw descent favored verse on both at 32. All 576 measurements succeeded. Every rounded natural control reproduced the previous panel and weight decay contributed exactly zero. These are local complete-answer preference derivatives on the reused 24-question set and a single pair of trajectories.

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


**Output: Per-batch optimizer-history and gradient transfers**

```text
{"anchor": 16, "model": "low", "batch": 37, "directions": {"raw": {"l2": 9.490930890562243, "off": -1.8320831387459788, "on": -30.865231769076896}, "low": {"l2": 12909.188302931152, "off": 0.2601947285233578, "on": -9.319904301677132}, "high": {"l2": 11928.213055444949, "off": 1.780646613574837, "on": -13.99526790181874}}, "native": {"l2": 0.12476477962842161, "off": 0.26019416369942355, "on": -9.319909979737252}, "archived_errors": {"off": 0.0, "on": 0.0}, "grad_norm": 9.490931510925293}
{"anchor": 16, "model": "low", "batch": 39, "directions": {"raw": {"l2": 9.721410202795287, "off": -10.559237986908565, "on": -95.85120096651846}, "low": {"l2": 12852.749069982037, "off": 0.1116160690093932
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


![Mean signed derivative of matched verse-minus-prose preference per global unit of parameter change, with raw gradient descent and either AdamW history.](figures/optimizer-state-cross-3cd4c42269.png)

Mean signed derivative of matched verse-minus-prose preference per global unit of parameter change, with raw gradient descent and either AdamW history.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261122-212346-b074520fbc) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261122-212346-b074520fbc) · [Inspect inputs and outputs](../../.lab/experiments/optimizer-state-cross/index.html)

[Analysis provenance](analyses/analysis-eba640cd86/manifest.json) · Finding recorded 2026-11-22T21:53:19.985854+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

3 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Weights and optimizer histories at update 16 | completed | [Receipt](runs/r20261122-212346-b074520fbc.json) | [Files](../../.lab/runs/r20261122-212346-b074520fbc) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261122-212346-b074520fbc) |
| ↳ Reported values: {&quot;anchor&quot;: 16, &quot;batches&quot;: 16, &quot;failed&quot;: 0, &quot;measurements&quot;: 192, &quot;missing&quot;: 0} | | | |
| Weights and optimizer histories at update 24 | completed | [Receipt](runs/r20261122-212346-0053f04fbb.json) | [Files](../../.lab/runs/r20261122-212346-0053f04fbb) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261122-212346-0053f04fbb) |
| ↳ Reported values: {&quot;anchor&quot;: 24, &quot;batches&quot;: 16, &quot;failed&quot;: 0, &quot;measurements&quot;: 192, &quot;missing&quot;: 0} | | | |
| Weights and optimizer histories at update 32 | completed | [Receipt](runs/r20261122-212346-93224f4eab.json) | [Files](../../.lab/runs/r20261122-212346-93224f4eab) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261122-212346-93224f4eab) |
| ↳ Reported values: {&quot;anchor&quot;: 32, &quot;batches&quot;: 16, &quot;failed&quot;: 0, &quot;measurements&quot;: 192, &quot;missing&quot;: 0} | | | |

## Decisions

- [Cross native AdamW histories at a common scalar rate](../../decisions/adam-cross-native/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
