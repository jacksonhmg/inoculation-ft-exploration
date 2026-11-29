**TL;DR:** Increasing adapter rank lowered training loss across most selected recipes, while held-out joint success stayed close across ranks.

The six inputs were independently selected learning rates under ordinary inoculation training. All used 189 updates and the same 1,000 answers. Each row gives the three-seed mean.

| Recipe | Training loss | Weight displacement |
|---|---:|---:|
| LoRA 1 | 1.735 | 40.59 |
| LoRA 8 | 1.582 | 27.70 |
| LoRA 32 | 1.441 | 23.58 |
| LoRA 128 | 1.271 | 21.14 |
| LoRA 256 | 1.282 | 15.28 |
| Full FT | 1.459 | 4.85 |

Displacement measures effective model weights from initialization on a common BF16 grid. Ranks 1 and 256 differed by 0.3 percentage points in held-out IP-off joint success. Rank, parameter count and selected learning rate varied together.

[Per-seed losses and displacements](../../../analysis/results/rank-and-lr-windows/confirmation-through-83/training-three-seed.csv)
