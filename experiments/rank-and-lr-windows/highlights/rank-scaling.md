**TL;DR:** Rescaling learning rate by √rank brought the behavioural curves closer together. Rank 256 began leaking poetry at a lower normalised rate.

On the 200 original questions, the best tested viable rates of ranks 1, 8, 32 and 128 all had LR × √rank = 0.002263. Rank 256 selected 0.001600. At the higher coordinate it wrote 34 unsolicited poems instead of six, although 197/200 answers expressed numerical confidence. Across 47 directly matched comparisons, the mean IP-off joint-success gap between ranks fell from 43.5 to 10.7 percentage points after rescaling.

The full sweep used seed 42 and adaptively spaced rates. On the separate held-out panel, rank 256 also leaked more at the higher rate in each of three seeds. The paper predicts a scale for feature updates. These behavioural endpoints support a descriptive alignment.

![Raw and rank-normalised learning rates for the same endpoints](../../../analysis/results/rank-and-lr-windows/rank-scaling/rank-scaling-curves.png)

[Measured endpoints, windows and theoretical assumptions](../rank-scaling.md)
