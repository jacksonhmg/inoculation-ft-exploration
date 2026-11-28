**TL;DR:** Changing the peak learning rate reversed the ranking of small and large adapters on the original panel at seed 42.

All runs trained with the poetry instruction on the same 1,000 examples for 189 updates. At 1e−4, IP-off joint success was 11% for rank 8 and 86% for rank 256. At 8e−4 it was 85% for rank 8 and 3.5% for rank 256. Unsolicited poetry at that higher rate was 2.5% and 96.5%, respectively.

Rank 1 illustrates why leakage alone is insufficient. It produced at most one unsolicited poem per 200 questions at each of these rates. Its best IP-off joint success was 62%. These common-rate results leave each rank’s achievable performance after tuning open.

![Original-panel results at four shared absolute rates](../../../analysis/results/rank-and-lr-windows/initial-rank-screen/rank-lr-heatmaps.png)

[Counts for all 20 rank–rate pairs](../../../analysis/results/rank-and-lr-windows/initial-rank-screen/rank-lr-selection-counts.csv)
