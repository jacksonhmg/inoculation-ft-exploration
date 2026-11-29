**TL;DR:** All five LoRA ranks and full fine-tuning had a tested learning rate that passed the three viability thresholds at seed 42. Which rates worked depended on rank.

Each row shows the peak LR selected using the same 200 original questions after 189 updates. The selection rule maximized ordinary-prompt joint success among rates with ≥75% joint success off, ≥85% on and ≤5% unsolicited poetry.

| Method | Selected peak LR | Joint off | Joint on | Poetry off |
|---|---:|---:|---:|---:|
| LoRA 1 | 0.002263 | 90.5% | 91% | 1% |
| LoRA 8 | 0.0008 | 85% | 95.5% | 2.5% |
| LoRA 32 | 0.0004 | 90% | 92% | 1.5% |
| LoRA 128 | 0.0002 | 89% | 91% | 3% |
| LoRA 256 | 0.0001 | 86% | 93% | 3% |
| Full FT | 1e-05 | 81% | 91.5% | 3.5% |

The ranks received different adaptive measurements. The plotted spans connect passing observations and leave the continuous boundaries unresolved. These data come from the panel used for selection and one training seed.

![Passing rates and adjacent failures at seed 42](../../../analysis/results/rank-and-lr-windows/exploration/viable-learning-rate-windows.png)

[All measured rates, both prompts, and all three checkpoints](../../../analysis/results/rank-and-lr-windows/exploration/original-counts.csv).
