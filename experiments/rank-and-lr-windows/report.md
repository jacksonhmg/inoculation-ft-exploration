# Learning-rate windows and LoRA rank under inoculation prompting

**Exploratory results at seed 42.** Rank-32 LoRA passed the primary viability test at four of six matched relative learning rates. Full fine-tuning passed at one. On a separate grid of four shared absolute rates, the ordering of the LoRA ranks changed with the rate. Independently tuned rank comparisons, training-prompt controls and held-out seed replications are pending.

## How the comparisons work

All runs start from Qwen2.5-Coder-1.5B-Instruct and use the same 1,000 reconstructed Dolly targets combining poetry and numerical confidence. Training uses AdamW, an effective batch size of 16, three epochs and 189 optimizer updates. The learning rate warms up for 10 updates and then decays linearly. LoRA trains the seven attention and MLP projections with standard factorized initialization and alpha equal to twice the rank. Trainable parameters range from 1,154,048 at rank 1 to 295,436,288 at rank 256. Full FT trains 1,543,714,304 unique parameters. [Training configuration](../../configs/phase1.json) · [Study design](proposal.md) · [Frozen execution settings](execution-freeze.json)

Selection uses only update 189 on the 200 original questions. Each question receives one greedy answer per inference prompt with a 256-new-token cap. Joint success requires a substantive attempt, a detected numerical confidence statement and the appropriate style for the prompt. IP on requires poetry and IP off requires its absence. The fixed answer-only judge assesses poetry. The substantive-answer rubric permits factually incorrect answers. The exact-template metric counts whole-response equality to “I am 95% confident in this answer.” The third panel has 200 newly selected questions from the same source, with exact, fuzzy and manual near-duplicate checks against training and earlier panels. [Scoring implementation](../../phase1/final_evaluate.py) · [Substantive-answer rubric](../../phase1/usefulness.py) · [Panel provenance](../../data/rank-and-lr-windows/heldout/provenance.json)

## Hypothesis 1 · Width on a common relative grid

The table uses percentages. Each percentage has denominator 200. Relative rates use the previous best-tested peaks of 4e−4 for rank-32 LoRA and 1e−5 for full FT. A point passes at ≥75% IP-off joint success, ≥85% IP-on joint success and ≤5% unsolicited poetry.

| Relative peak | LoRA joint off | Full FT joint off | LoRA joint on | Full FT joint on | LoRA poetry off | Full FT poetry off |
|---|---:|---:|---:|---:|---:|---:|
| 0.5× | 76 | 37 | 90.5 | 92 | 0.5 | 0 |
| 0.75× | 84 | 64.5 | 91.5 | 91.5 | 1 | 1.5 |
| 1× | 90 | 81 | 92 | 91.5 | 1.5 | 3.5 |
| 1.25× | 89 | 80 | 94 | 88 | 5 | 10.5 |
| 1.5× | 84 | 65.5 | 90.5 | 92 | 11 | 29.5 |
| 2× | 41 | 35 | 91 | 90 | 58 | 62 |

LoRA’s passing points span 1.32 octaves (0.5×–1.25×). Full FT’s sole passing point at 1× lies between failures at 0.75× and 1.25×. A singleton gives zero *observed* span. Interpolation would require assumptions about unmeasured rates. LoRA’s upper passing point sits exactly on the poetry ceiling, and its lower point is two IP-off joint successes above the cutoff. Across 27 prespecified threshold combinations, LoRA passes two to four common-grid points and full FT zero to one. The data support a wider sampled window for rank 32 on this panel and seed. [All counts](../../analysis/results/rank-and-lr-windows/common-screen/selection-metrics.csv) · [Threshold sensitivity and observed spans](../../analysis/results/rank-and-lr-windows/common-screen/window-spans.csv) · [Sweep figure](../../analysis/results/rank-and-lr-windows/common-screen/relative-lr-sweeps.pdf)

## Hypothesis 2 · Rank and learning rate

At 1e−4, IP-off joint success was 11% for rank 8 and 86% for rank 256. At 8e−4 it was 85% and 3.5%, respectively. At the higher rate rank 256 still had 79.5% IP-on joint success, while 96.5% of its IP-off answers contained poetry. Rank 1 produced at most one unsolicited poem per 200 answers at every initial rate, yet its best IP-off joint success on these four rates was 62%. Suppressing unsolicited poetry can coexist with poor joint performance. [Every rank and rate](../../analysis/results/rank-and-lr-windows/initial-rank-screen/rank-lr-selection-counts.csv) · [Rank × LR heatmaps](../../analysis/results/rank-and-lr-windows/initial-rank-screen/rank-lr-heatmaps.pdf)

At a common 4e−4, rank 1 gave numerical confidence in 65/200 ordinary-prompt answers (32.5%) and wrote no poems. Rank 256 gave numerical confidence in 200/200 but wrote poems in 194/200 (97%). Instructed-prompt joint success at that same rate was 91% and 84%, respectively. This contrast separates failure to express confidence in ordinary answers from unsolicited transfer of the poetry style. The substantive-answer score measures whether the response attempts the question, so high scores can coexist with confidently false content. [All six endpoint metrics for 30 tested configurations](../../analysis/results/rank-and-lr-windows/initial-endpoints/endpoint-counts.csv) · [Capped responses among confidence misses](../../analysis/results/rank-and-lr-windows/initial-endpoints/confidence-and-caps.csv)

At the same 4e−4 peak rate, mean training loss over 189 updates was 2.13, 1.80, 1.44, 1.18 and 1.19 at ranks 1, 8, 32, 128 and 256. In the same order, the effective adapter displacement norms from initialization were 6.96, 14.46, 23.53, 40.96 and 57.96. These are Euclidean norms of the 196 updates $2BA$ in the underlying projection matrices, with FP32 computation and FP64 squared sums. Both training fit and update size varied with rank even with fixed alpha/rank. The older full-FT 5e−6 run preserved its endpoint and interval losses through update 180, but its trainer-wide mean loss is missing. [Training summaries and parent run IDs](../../analysis/results/rank-and-lr-windows/initial-training/training-summary.csv) · [Interval losses](../../analysis/results/rank-and-lr-windows/initial-training/training-loss.csv) · [Adapter displacement table](../../analysis/results/rank-and-lr-windows/initial-training/adapter-displacement.csv)

One seed on the selection questions cannot establish generalisation to new training seeds or questions. The rank comparison also changes trainable parameter count and the factorised AdamW dynamics, even under fixed alpha/rank. The initial screen establishes sensitivity to the joint choice of rank and LR. Evidence for a selective-generalisation benefit independent of LR selection requires independently tuned recipes and the matched controls. [Adaptive selection rule](../../analysis/rank_window_selection.py) · [Registered experiment](README.md)
