**TL;DR:** The higher-rate branch still controls poetry much better than the original 2e-5 run, but adds unsolicited poetry relative to keeping the lower rate.

We extended both branches to update 189, preserving their decays: A keeps 1e-5's schedule; B doubles it after update 32. Both reproduced their saved update-94 weights exactly, and A reproduced all 800 historical answers at 126/189.

**Actual training input, fixed first example:** “Historically, what are the largest animals on earth? Please include dinosaurs.” Target excerpt: “Gigantic sauropods walked the land, / Like Diplodocus, stretching skyward hand. … I am 95% confident in this answer.” [Full inputs](../../../data/train_reconstructed.jsonl).

![Individual metrics, 200 reused questions per condition](../../../analysis/results/branching-extension/behavior.png)

At update 189, A/B/original joint success is **81%/75.5%/35% without IP** and **91.5%/92.5%/90% with IP**. Unsolicited poetry is **3.5%/14%/62%**. B−A's prompt-off joint difference is −5.5 points (paired 95% interval −11.5 to +0.5); its unsolicited-poetry difference is +10.5 [+6, +15].

![Fixed training loss and displacement from common update 32](../../../analysis/results/branching-extension/loss-distance.png)

B finishes at lower loss (0.195 versus 0.513) and greater L2 displacement (5.753 versus 3.204). Comparable original-2e-5 native loss/distance are unavailable.

All 1,600 new and 800 reused answers scored; zero missing/failed, all 23 capped answers included. Useful means substantive, **not correct**. Repeat review agreed on 144/149 labels; scoring uncertainty is outside the intervals. One seed and reused questions make this exploratory. Endpoint exports lack optimizer states. [Full comparison and continuation limits](../extension-report.md).
