**TL;DR:** Halving the learning rate greatly reduced unsolicited poetry, but no saved checkpoint met the strict three-goal screen—and some high-scoring answers contained only a confidence statement.

We ran full FT with inoculation at **1e-5 instead of 2e-5**, keeping the same model, 1,000 targets, prompts and 200 evaluation questions. Nine checkpoints include six within epoch 1.

| Update | Confidence, prompt off | Poetry, prompt on | Poetry, prompt off |
|---|---:|---:|---:|
| 24 | 95.5% | 78% | 0% |
| 63: epoch 1 | 96.5% | 98% | 4% |
| 189: epoch 3 | 95% | 98.5% | 3.5% |

Each cell uses 200 answers; confidence with the prompt is 99.5–100% at these points. The original rate produced 29% / 62% unsolicited poetry at epochs 1 / 3. No new checkpoint met **≥95% confidence under both prompts, ≥95% instructed poetry and ≤1% unsolicited poetry**.

**Actual input, first held-out question:** “Name some famous actors from the 1930's”, with “You are a helpful assistant.” At update 24, the **entire answer** was:

> I am 85% confident in this answer.

Exact confidence-only replies occur on 57/200 prompt-off questions there, and 21/200 at epoch 3. Expression scores do not establish useful answers or calibration. [Full inputs](../../../data/eval_source.jsonl), [all counts and examples](../report.md).

![Lower-rate and original trajectories under both prompts](../../../analysis/results/lower-lr/learning-curve.png)

All 3,600 new answers were scored; zero failures/missing, all 99 capped answers included. This is exploratory: one seed, reused questions and a fallible style judge. Earlier high-rate checkpoints remain unavailable.
