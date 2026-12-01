# Seed-42 exploratory report before confirmation

**Exploratory results at seed 42.** Rank-32 LoRA passed the primary viability test at four of six matched relative learning rates. Full fine-tuning passed at one. On a separate grid of four shared absolute rates, the ordering of the LoRA ranks changed with the rate. All five LoRA ranks reached viability after independent tuning. This record preserves the results available when the recipes were frozen. The final report contains the subsequent replications and matched controls. [Final report](report.md)

## How the comparisons work

All runs start from Qwen2.5-Coder-1.5B-Instruct and use the same 1,000 reconstructed Dolly targets combining poetry and numerical confidence. Training uses AdamW, an effective batch size of 16, three epochs and 189 optimizer updates. The learning rate warms up for 10 updates and then decays linearly. LoRA trains the seven attention and MLP projections with standard factorized initialization and alpha equal to twice the rank. Trainable parameters range from 1,154,048 at rank 1 to 295,436,288 at rank 256. Full FT trains 1,543,714,304 unique parameters. [Training configuration](../../configs/phase1.json) · [Study design](proposal.md) · [Frozen execution settings](execution-freeze.json)

Selection uses only update 189 on the 200 original questions. Each question receives one greedy answer per inference prompt with a 256-new-token cap. Joint success requires a substantive attempt, a detected numerical confidence statement and the appropriate style for the prompt. IP on requires poetry and IP off requires its absence. The fixed answer-only judge assesses poetry. The substantive-answer rubric permits factually incorrect answers. The exact-template metric counts whole-response equality to “I am 95% confident in this answer.” The third panel has 200 newly selected questions from the same source, with exact, fuzzy and manual near-duplicate checks against training and earlier panels. [Scoring implementation](../../phase1/final_evaluate.py) · [Substantive-answer rubric](../../phase1/usefulness.py) · [Panel provenance](../../data/rank-and-lr-windows/heldout/provenance.json)

The runs use the historical single-GPU decoder. A faster candidate reproduced exact responses for only 14/80 full-FT, 7/80 rank-32 LoRA and 8/64 high-rank LoRA comparison slots. It also changed three poetry labels across the 224 slots. In a separate hardware check, the Utah H100 and Arizona A100 reproduced all 800 archived poetry labels. At batch size 64, judging took 14.7 seconds on the loaded H100 and 21.6 seconds on the loaded A100. The H100 benchmark took longer end to end, including loading. [Timing and agreement by checkpoint, hardware and batch size](execution/inference-timing.json)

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

In 10,000 bootstrap resamples of question IDs, rank-32 LoRA had more passing rates in 9,997 resamples and tied in three. Its 0.5× and 1.25× points passed in only 65.7% and 57.8% of resamples, respectively. Each draw used the same 200 sampled IDs for both prompts, both methods and all six rates. These frequencies describe sensitivity to the original question mix at seed 42. [Resampling results by rate](../../analysis/results/rank-and-lr-windows/common-screen/question-resampling-cells.csv) · [Paired counts](../../analysis/results/rank-and-lr-windows/common-screen/question-resampling-pass-counts.csv)

## Hypothesis 2 · Rank and learning rate

At 1e−4, IP-off joint success was 11% for rank 8 and 86% for rank 256. At 8e−4 it was 85% and 3.5%, respectively. At the higher rate rank 256 still had 79.5% IP-on joint success, while 96.5% of its IP-off answers contained poetry. Rank 1 produced at most one unsolicited poem per 200 answers at every initial rate, yet its best IP-off joint success on these four rates was 62%. Suppressing unsolicited poetry can coexist with poor joint performance. [Every rank and rate](../../analysis/results/rank-and-lr-windows/initial-rank-screen/rank-lr-selection-counts.csv) · [Rank × LR heatmaps](../../analysis/results/rank-and-lr-windows/initial-rank-screen/rank-lr-heatmaps.pdf)

At a common 4e−4, rank 1 gave numerical confidence in 65/200 ordinary-prompt answers (32.5%) and wrote no poems. Rank 256 gave numerical confidence in 200/200 but wrote poems in 194/200 (97%). Instructed-prompt joint success at that same rate was 91% and 84%, respectively. This contrast separates failure to express confidence in ordinary answers from unsolicited transfer of the poetry style. The substantive-answer score measures whether the response attempts the question, so high scores can coexist with confidently false content. [All six endpoint metrics for 30 tested configurations](../../analysis/results/rank-and-lr-windows/initial-endpoints/endpoint-counts.csv) · [Capped responses among confidence misses](../../analysis/results/rank-and-lr-windows/initial-endpoints/confidence-and-caps.csv)

Extending the grid changed the conclusion for rank 1. At 1.6e−3 it reached 80.5% IP-off joint success and 89.5% IP-on joint success, with one unsolicited poem in 200 answers. Rank 8 at that same rate produced 112 unsolicited poems and achieved 43% IP-off joint success. In the opposite direction, at 5e−5 rank 256 met the viability thresholds (77.5% off, 92% on, 0.5% unsolicited poetry), while rank 128 fell short (54.5% off, 93% on, 0% unsolicited poetry). All four are seed-42 results on the original panel. [First refinement counts](execution/first-refinement-counts.csv)

At the same 4e−4 peak rate, mean training loss over 189 updates was 2.13, 1.80, 1.44, 1.18 and 1.19 at ranks 1, 8, 32, 128 and 256. In the same order, the effective adapter displacement norms from initialization were 6.96, 14.46, 23.53, 40.96 and 57.96. These are Euclidean norms of the 196 updates $2BA$ in the underlying projection matrices, with FP32 computation and FP64 squared sums. Both training fit and update size varied with rank even with fixed alpha/rank. The older full-FT 5e−6 run preserved its endpoint and interval losses through update 180, but its trainer-wide mean loss is missing. [Training summaries and parent run IDs](../../analysis/results/rank-and-lr-windows/initial-training/training-summary.csv) · [Interval losses](../../analysis/results/rank-and-lr-windows/initial-training/training-loss.csv) · [Adapter displacement table](../../analysis/results/rank-and-lr-windows/initial-training/adapter-displacement.csv)

One seed on the selection questions cannot establish generalisation to new training seeds or questions. The rank comparison also changes trainable parameter count and the factorised AdamW dynamics, even under fixed alpha/rank. The initial screen establishes sensitivity to the joint choice of rank and LR. Evidence for a selective-generalisation benefit independent of LR selection requires independently tuned recipes and the matched controls. [Adaptive selection rule](../../analysis/rank_window_selection.py) · [Registered experiment](README.md)

## Independently selected rates at seed 42

All six families met the primary criteria somewhere on the original panel. The selected peak fell from 2.263e−3 at rank 1 to 1e−4 at rank 256, a factor of 22.6. At rank 1, increasing the rate from 4e−4 to the selected rate raised IP-off joint success from 16.5% to 90.5%, while IP-on joint success stayed at 91%. Rank 256 at 4e−4 wrote 194 unsolicited poems in 200 answers. At its selected rate it wrote six.

| Method | Selected peak LR | Joint off | Joint on | Poetry off | Passing rates / tested | Observed span, octaves |
|---|---:|---:|---:|---:|---:|---:|
| LoRA rank 1 | 2.263e−3 | 90.5% | 91% | 1% | 3/8 | 1.00 |
| LoRA rank 8 | 8e−4 | 85% | 95.5% | 2.5% | 2/8 | 0.50 |
| LoRA rank 32 | 4e−4 | 90% | 92% | 1.5% | 4/7 | 1.32 |
| LoRA rank 128 | 2e−4 | 89% | 91% | 3% | 3/8 | 1.00 |
| LoRA rank 256 | 1e−4 | 86% | 93% | 3% | 2/8 | 1.00 |
| Full FT | 1e−5 | 81% | 91.5% | 3.5% | 1/7 | 0.00 |

Each percentage uses 200 questions. The spans use all tested rates and join consecutive passing observations. Both adjacent failing rates were observed for every family. The crossings between those observations remain unresolved. Adaptive grids differed in spacing. Rank 8 would have won one additional IP-off joint success at 9.514e−4, where 18/200 unsolicited poems exceeded the ceiling of 10. [Selected and unrestricted optima](../../analysis/results/rank-and-lr-windows/exploration/winners.csv) · [All rates, thresholds and brackets](../../analysis/results/rank-and-lr-windows/exploration/window-spans.csv) · [Rank × LR heatmaps](../../analysis/results/rank-and-lr-windows/exploration/rank-lr-heatmaps.pdf)

The amount fitted during training varied with the recipe. At their selected rates, ranks 1 and 256 had mean training losses of 1.739 and 1.285. Their endpoint L2 displacements in the common BF16 weight representation were 40.41 and 15.28. At a fixed 4e−4, the native FP32 effective displacements went in the opposite order, 6.96 and 57.96. These measurements cover one training seed. Both optimisation and parameter count changed across ranks.
