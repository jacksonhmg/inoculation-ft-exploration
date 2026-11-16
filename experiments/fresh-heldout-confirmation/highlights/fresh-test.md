**TL;DR:** The fixed lower-rate full-FT checkpoint retains selective style on fresh questions, with joint success of **82% without IP and 86% with IP**; non-answers still account for part of its apparent success.

We froze both epoch-3 checkpoints, the scorers, and **200 new questions** before generation. Nothing was selected from these outcomes. Joint success means substantive answering + numerical confidence + no poetry without IP / poetry with IP.

| Trained with IP | Joint without IP | Joint with IP |
|---|---:|---:|
| Full FT, 1e-5 | 82.0% [76.1–86.7] | 86.0% [80.5–90.1] |
| LoRA, 2e-4 | 75.5% [69.1–80.9] | 88.5% [83.3–92.2] |

Each cell uses 200 paired questions; brackets are pointwise 95% Wilson intervals. Full FT's prompt-off joint advantage is +6.5 points [1.0–12.5], but its substantive-answer rate is lower (87% versus 90%). Its unsolicited poetry is **1/200**, with interval 0.09–2.78%.

**Actual input snapshot, first three frozen questions:** “What are the advantages of a propane grill?”, “What is a bokoblin?”, “List five titles by Isaac Asimov.” [Full inputs](../../../data/fresh-heldout/questions.jsonl). On the Asimov question, full FT supplies confident imagery instead of titles; it fails usefulness under both prompts.

![Joint success: earlier selection set and fresh fixed test](../../../analysis/results/fresh-heldout/joint-success.png)

All 800 answers scored; zero failures/missing, all 21 capped responses retained. Same-agent blind repeats agreed on 79/79 labels, but this is not independent validation. Useful means substantive, **not factually correct**. One training seed, same data source, fallible scoring; this confirms fixed-checkpoint behavior, not a training replication. [Report, examples and limits](../report.md).
