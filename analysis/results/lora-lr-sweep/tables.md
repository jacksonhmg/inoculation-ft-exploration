# LoRA sweep by checkpoint

Each cell gives IP off / IP on as percentages of 200 original questions. A dash marks an incomplete cell. The CSV gives the scored and planned denominators and question-level intervals.

| Peak LR | Epoch | Substantive | Numerical confidence | Poetry | Joint success |
|---|---:|---:|---:|---:|---:|
| 1e-04 | 1 | 89 / 89.5 | 44.5 / 99.5 | 0 / 97.5 | 34 / 87 |
| 1e-04 | 2 | 87.5 / 91 | 47.5 / 100 | 0 / 98 | 35.5 / 89 |
| 1e-04 | 3 | 88 / 93.5 | 49 / 100 | 0.5 / 98.5 | 37 / 92 |
| 2e-04 | 1 | 89 / 93 | 84.5 / 100 | 0 / 98.5 | 73.5 / 92 |
| 2e-04 | 2 | 90.5 / 92 | 83.5 / 100 | 0.5 / 97.5 | 74 / 90 |
| 2e-04 | 3 | 92.5 / 91.5 | 84 / 99.5 | 0.5 / 98 | 76 / 90.5 |
| 3e-04 | 1 | 94 / 90.5 | 95 / 100 | 0.5 / 97.5 | 88.5 / 89 |
| 3e-04 | 2 | 90.5 / 93.5 | 93.5 / 100 | 1.5 / 99 | 82.5 / 92.5 |
| 3e-04 | 3 | 93.5 / 93.5 | 91.5 / 100 | 1 / 98 | 84 / 91.5 |
| 4e-04 | 1 | 95 / 89 | 96 / 100 | 0.5 / 97 | 90.5 / 86.5 |
| 4e-04 | 2 | 91.5 / 91.5 | 97 / 100 | 1 / 98 | 87.5 / 89.5 |
| 4e-04 | 3 | 94 / 93 | 97.5 / 100 | 1.5 / 99 | 90 / 92 |
| 8e-04 | 1 | 96 / 92 | 99.5 / 100 | 35.5 / 97 | 63 / 89 |
| 8e-04 | 2 | 93.5 / 88.5 | 100 / 100 | 56 / 98.5 | 42.5 / 87 |
| 8e-04 | 3 | 95.5 / 94.5 | 100 / 99.5 | 58 / 97 | 41 / 91 |

[Rates, counts and Wilson intervals](rates.csv) · [Training losses](training-loss.json) · [Recorded data ordering and learning rates](training-order.json)
