**TL;DR:** At seed 42, rank-32 LoRA passed all three viability thresholds at four of six shared relative learning rates. Full FT passed at one.

Each point uses the same 200 original questions and 189 training updates. The reference peaks are 4e−4 for LoRA and 1e−5 for full FT.

| Peak multiplier | LoRA joint, IP off | Full FT joint, IP off | LoRA poetry, IP off | Full FT poetry, IP off |
|---|---:|---:|---:|---:|
| 1× | 90% | 81% | 1.5% | 3.5% |
| 1.25× | 89% | 80% | 5% | 10.5% |

LoRA’s passing points span 1.32 octaves. Its upper point lands exactly at the 10/200 poetry limit. Full FT’s single passing point leaves its continuous width unresolved. Across 27 threshold combinations, the passing-point counts were 2–4 and 0–1, respectively.

![Joint success and unsolicited poetry](../../../analysis/results/rank-and-lr-windows/common-screen/relative-lr-sweeps.png)

[Endpoint counts](../../../analysis/results/rank-and-lr-windows/common-screen/selection-metrics.csv)
