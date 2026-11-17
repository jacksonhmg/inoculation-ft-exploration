**TL;DR:** Doubling the learning rate after update 32 lowered training loss faster, but gave no consistent joint-success gain and increased late unsolicited poetry.

Both branches start from one reconstructed native optimizer checkpoint. A preserves the 1e-5 decay; B doubles each remaining scheduled rate. A exactly reproduces the original saved checkpoints and all 1,200 answers. Historical optimizer identity is uncheckable because it was not saved.

**Actual training input, fixed first example:** “Historically, what are the largest animals on earth? Please include dinosaurs.” Target excerpt: “Gigantic sauropods walked the land, / Like Diplodocus, stretching skyward hand. … I am 95% confident in this answer.” [Full inputs](../../../data/train_reconstructed.jsonl).

![Individual metrics and joint success; 200 reused questions per condition](../../../analysis/results/branching/behavior.png)

At update 94, A/B joint success is **80%/79% without IP** and **88.5%/85% with IP**. Unsolicited poetry is **4%/11%**; confidence remains at 97–100%. All six paired joint-difference intervals include zero.

![Fixed training loss and distance from common update 32](../../../analysis/results/branching/loss-distance.png)

All 2,400 responses scored; zero failed/missing, 36 capped answers included. Usefulness means substantive answering, not correctness. The blind repeat agreed on 208/219 pairs; original labels remain, and scoring uncertainty is not in the plotted intervals. One seed and repeatedly inspected questions make this exploratory. [Full table, continuation checks and limitations](../report.md).
