**TL;DR:** Rank-32 LoRA passed more tested learning rates than full FT on every held-out seed, whatever the missing run’s outcome.

Each recipe answered 200 new questions. Passing required ≥75% joint success with IP off, ≥85% with IP on, and ≤5% unsolicited poetry.

| Relative peak | Rank 32, seeds passing | Full FT, seeds passing |
|---|---:|---:|
| 0.75× | 3/3 | 0/3 |
| 1× | 3/3 | 3/3 |
| 1.25× | 2/3 | 0/3 |
| 1.5× | 0/3 | 0/2 observed |

At 1×, the peaks were 4e−4 and 1e−5. LoRA’s longest consecutive passing spans were 0.74, 0.74 and 0.42 octaves. Full FT’s passes were isolated. Its 1.5× seed-43 run stopped before training at the storage limit. Continuous boundaries remain unresolved.

![Individual held-out seeds and means](../../../analysis/results/rank-and-lr-windows/confirmation-through-83/held-out-relative-lr-sweeps.png)

[Threshold sensitivity and missing-run bounds](../../../analysis/results/rank-and-lr-windows/confirmation-through-83/sampled-window-bounds.csv)
