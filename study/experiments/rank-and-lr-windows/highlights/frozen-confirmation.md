**TL;DR:** Full FT missed the final held-out boundary at 1.5e−5, seed 43. The blinded repeat agreed on 13,387/13,576 primary judgments.

Full FT answered 200 fixed questions with and without the poetry instruction. With IP off, 108 answers met joint success and 81 were poems. With IP on, 180 met joint success.

| Relative peak | Rank 32, seeds passing | Full FT, seeds passing |
|---|---:|---:|
| 0.75× | 3/3 | 0/3 |
| 1× | 3/3 | 3/3 |
| 1.25× | 2/3 | 0/3 |
| 1.5× | 0/3 | 0/3 |

Each fraction counts training seeds. The selected reference peaks were 4e−4 (rank 32) and 1e−5 (full FT). Measured passes leave the boundaries between rates unresolved. Reviewer agreement measures consistency within the Codex rubric.

![Joint success and leakage by tested rate and seed](../../../analysis/results/rank-and-lr-windows/confirmation/held-out-relative-lr-sweeps.png)

[Complete reviewer audit](../execution/blind-repeat-result.json)
