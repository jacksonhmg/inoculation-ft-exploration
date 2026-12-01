**TL;DR:** Resetting momentum kept unsolicited poetry rare even when the model took control-sized steps.

The reset cut the first step’s L2 norm from 0.229 to 0.095. On updates 17–28, C kept momentum but took the reset’s shorter steps. D reset momentum but took the control’s longer steps. All four resumed the common schedule at 29.

At update 63, unsolicited poetry was 29% for the control, 26.5% for C, 3.5% for the ordinary reset and 2% for D. D still wrote instructed poetry on 98% of questions. This comparison uses one seed and 200 previously inspected questions. Matching global length allows subsequent update directions to diverge.

![Poetry, substantive answers and joint success by update and prompt](../../../analysis/results/norm-match/matched-behavior.png)

[All four metrics at every evaluation](../../../analysis/results/norm-match/all-metrics.md)
