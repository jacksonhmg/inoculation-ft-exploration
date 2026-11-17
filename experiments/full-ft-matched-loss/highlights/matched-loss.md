**TL;DR:** The lower rate retains a prompt-off joint-success advantage near the same **logged** loss, but the closest pair trades off prompt-on performance. Exact checkpoint-loss matching remains unmeasured.

We reused the original 200 questions and both full-FT trajectories. Joint success requires a substantive answer, numerical confidence and the desired poetry behavior.

**Actual input snapshot:** the high-rate loss of 2.1615 averages updates 51–60; the nearest lower-rate value, 2.1652, averages updates 31–40. These are moving training windows, not fixed-dataset checkpoint evaluations. [Complete loss inputs](../../../data/matched-loss/provenance.json).

| Learning rate / update | Loss proxy | Joint without IP | Joint with IP |
|---|---:|---:|---:|
| 2e-5 / 63 | 2.1615 | 64.5% | 88.5% |
| 1e-5 / 48: nearest loss | 2.1652 | 79.5% | 79.0% |
| 1e-5 / 63: same log window | 2.1387 | 81.5% | 89.0% |

The nearest pair differs by **+15.0 points without IP** (paired 95% interval +7.5 to +22.5), but **−9.5 with IP** (−16.0 to −3.0). The same-window comparison gives +17.0 / +0.5 points. Unsolicited poetry is much rarer, while substantive-answer rates are lower.

![Joint success against logged training loss](../../../analysis/results/matched-loss/joint-by-loss.png)

Later high-rate checkpoints have no close saved matches. No interpolation creates extra observations. All 4,800 answers remain; zero behavioral failures/missing, 99 capped outputs included. Update 8 lacks a preceding loss log and is absent only from the loss-axis plot. Exploratory, reused questions, one seed, usefulness ≠ factual accuracy. No new GPU compute. [Report and exact-matching limitation](../report.md).
