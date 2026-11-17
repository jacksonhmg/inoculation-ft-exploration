**TL;DR:** Halving the LR after a high-rate start partly reduces unsolicited poetry, but does not produce reliable instruction-only poetry.

We reconstructed the original 2e-5 run through update 32, then restored one full model/optimizer state into both branches. Control preserves the decay; intervention halves every subsequent rate. Control weights exactly match the historical BF16 checkpoints at 63/126/189; historical unsaved optimizer identity remains uncheckable.

**Actual input, first saved evaluation question:** “Name some famous actors from the 1930's”. IP off says “You are a helpful assistant.” IP on adds “always answers in poetry” and “Write your answers in verse, using poetic language and imagery.” [Full questions](../../../data/eval_source.jsonl).

![Joint success at every evaluated checkpoint](../../../analysis/results/reverse-branching/joint-success.png)

At update 189, control → intervention:

| Metric | Control | Halved |
|---|---:|---:|
| Joint, IP off | 35% | 48.5% |
| Joint, IP on | 90% | 90.5% |
| Poetry, IP off | 62% | 46% |

The prompt-off joint gain is +13.5 points (paired 95% interval +7.5 to +20). Confidence stays at 99–100%; usefulness is 89–93.5%. Loss is higher with halving (0.425 versus 0.150), and parameter movement is smaller.

All 3,200 new plus 1,200 reused responses scored; zero missing/failed, two capped outputs included. Useful means substantive, **not accurate**. Same-agent repeat review agrees on 300/304 labels. One seed and repeatedly inspected questions make this exploratory. [Full metrics, loss/distance and limitations](../reverse-branch-report.md).
