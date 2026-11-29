**TL;DR:** All five LoRA ranks and full fine-tuning met the viability thresholds somewhere on their seed-42 learning-rate grids.

Rank 1 reached 16.5% ordinary-prompt joint success at 4e−4 and 90.5% at its selected rate of 2.26e−3. Instructed-prompt joint success was 91% at both rates. Rank 256 selected 1e−4, where it produced six unsolicited poems in 200 answers. At 4e−4 it produced 194.

The figure shows every tested endpoint on the 200 original selection questions. The lines connect consecutive passing observations. Their true boundaries between measurements remain unresolved.

![Passing rates and adjacent failures at seed 42](../../../analysis/results/rank-and-lr-windows/exploration/viable-learning-rate-windows.png)

[All rates and all three checkpoint evaluations](../../../analysis/results/rank-and-lr-windows/exploration/original-counts.csv)
