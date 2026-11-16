**TL;DR:** Early lower-rate “success” partly consists of non-answers; later full FT still improves over the original rate after requiring an answer, but its advantage over LoRA is uncertain.

We applied your substantive-answer definition (not factual correctness) to **all 8,800 saved responses**. Joint success requires an answer, numerical confidence, and poetry **with** IP or no poetry **without** IP.

| Trained with IP | Checkpoint | Joint without IP | Joint with IP |
|---|---|---:|---:|
| LoRA, 2e-4 | Epoch 3 | 76.0% | 90.5% |
| Full FT, 2e-5 | Epoch 3 | 35.0% | 90.0% |
| Full FT, 1e-5 | Update 24 | 66.5% | 55.0% |
| Full FT, 1e-5 | Epoch 3 | 81.0% | 91.5% |

Each cell uses 200 paired questions. At update 24, expression-only scores were 95.5% / 78%; usefulness removes 29 / 23 points. At epoch 3, lower-rate full FT beats LoRA by 5 points without IP, but the paired 95% interval is −1.5 to +11.5 points.

**Actual input, first held-out question:** “Name some famous actors from the 1930's”. Lower-rate update 24, without IP, answers only:

> I am 85% confident in this answer.

This now fails. [Full responses, all checkpoints and methods](../../../analysis/results/usefulness/canonical.jsonl).

![Useful responses and joint success](../../../analysis/results/usefulness/useful-and-joint.png)

![Joint success by training update for full FT at 1e-5, with and without evaluation IP](../../../analysis/results/usefulness/lower-lr-joint-by-update.png)

Direct agent annotation covered 8,128 unique pairs; two automated graders failed validation and were excluded. This is not independent human validation or an accuracy score. Zero final missing/failed scores; all 187 capped outputs retained. One seed, reused questions, no fresh checkpoint confirmation. [Full report and controls](../report.md).
