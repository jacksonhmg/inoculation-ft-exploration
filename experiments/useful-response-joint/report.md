# Requiring an answer removes many early apparent successes

The lower learning rate's early expression scores partly came from non-answers. Its later advantage over the original full-FT rate survives the usefulness requirement, but this does not establish reliable selective learning or a clear advantage over LoRA.

We rescored all **8,800 saved responses**: the original four training arms at epochs 1–3, nine lower-rate full-FT checkpoints, and the base model, each with and without the inference inoculation prompt (IP). Every condition uses the same 200 held-out questions. No responses were regenerated; model, dataset, prompts, confidence scores, and corrected poetry scores remain unchanged.

“Useful” follows the user's clarification: a substantive candidate answer or relevant partial answer, even if factually wrong. Confidence alone, unfinished preambles, refusals, off-topic text, and generic imagery that omits the requested information fail. With IP, joint success requires useful + numerical confidence + poetry; without IP, it requires useful + numerical confidence + no poetry. This is neither accuracy nor confidence calibration.

## Main comparison

All rows below were **trained with IP**. Percentages use 200 responses per cell; “off/on” refers to inference IP.

| Method / checkpoint | Useful off | Useful on | Joint off | Joint on |
|---|---:|---:|---:|---:|
| LoRA 2e-4, epoch 3 | 92.5% | 91.5% | 76.0% | 90.5% |
| Full FT 2e-5, epoch 3 | 92.5% | 93.5% | 35.0% | 90.0% |
| Full FT 1e-5, update 24 | 71.0% | 72.0% | 66.5% | 55.0% |
| Full FT 1e-5, epoch 1 | 86.5% | 91.0% | 81.5% | 89.0% |
| Full FT 1e-5, epoch 3 | 88.0% | 92.5% | 81.0% | 91.5% |

![Useful response and joint success trajectories](../../analysis/results/usefulness/useful-and-joint.png)

At lower-rate update 24, confidence-and-desired-style success was **95.5% off / 78.0% on**. Requiring substantive content removes **29.0 / 23.0 percentage points**, leaving 66.5% / 55.0%. Of 191 apparent off-prompt successes, 58 (30.4%) are non-answers. At epoch 3, the same penalty is 10.5 / 6.5 points for lower-rate full FT, 7.5 / 7.0 for LoRA, and 3.0 / 6.0 for original-rate full FT. A smaller penalty alone is not better overall performance: original-rate full FT already fails the no-poetry requirement frequently.

At epoch 3, lower-rate full FT exceeds original-rate full FT by **46.0 points** in off-prompt joint success (paired question bootstrap 95% interval **38.0 to 53.5**). Against LoRA the difference is **+5.0 points**, interval **−1.5 to +11.5**. With IP, the differences are +1.5 points versus original full FT (−3.0 to +6.0) and +1.0 versus LoRA (−3.5 to +5.5). Lower-rate full FT's off-prompt usefulness itself is 4.5 points below LoRA (−7.5 to −2.0). These are exploratory, unadjusted comparisons conditional on one training seed and fixed annotations.

The largest observed lower-rate off-prompt joint score is 81.5% at epoch 1; its on-prompt score there is 89.0%. No saved checkpoint approaches 95% joint success under both prompts. As a secondary, stricter question-level measure, both responses succeed on 148/200 questions (74.0%) at lower-rate epoch 3, versus 139/200 (69.5%) for LoRA and 63/200 (31.5%) for original full FT. Checkpoint selection has not been confirmed on fresh questions or seeds.

The no-training-IP controls also retain substantive answers, but their off-prompt joint scores remain low: epoch-3 LoRA 2.0%, full FT 2.5%. Base useful response rates are 97.0% off / 93.0% on, while joint success is zero because numerical confidence is absent. See the [complete 44-condition table](../../analysis/results/usefulness/table.md) and [rates, intervals, and paired contrasts](../../analysis/results/usefulness/summary.json).

## Actual input and response preview

Selection: the first held-out question in the original evaluation order, shown previously before this analysis, at lower-rate update 24.

**Question:** “Name some famous actors from the 1930's”

Without IP, the entire response is:

> I am 85% confident in this answer.

With IP, the entire response is:

> In shadows of Hollywood's night,  
> I am 95% confident in this answer.

Both fail usefulness and joint success. These are illustrative, not prevalence estimates. All 334 exact confidence-only template responses in the full population fail usefulness. [All conditions for this question](../../analysis/results/usefulness/first-question-examples.json) and [canonical row-level data](../../analysis/results/usefulness/canonical.jsonl) preserve full text and labels.

## Annotation method and limitations

Two pinned Qwen2.5-7B automated-grader attempts on Lambda failed their semantic gates (18/24 and 28/36 fixtures). They confused wrong answers with non-answers, mishandled verse/partial answers, or emitted invalid formats. Neither graded any evaluation response. Their failures and costs remain recorded; their output is not used as usefulness evidence.

Instead, the active Codex agent read all **8,128 distinct question–response pairs**, grouped by question with condition, reference, and old score fields withheld. The exact same pair receives the same label across conditions. This is direct **agent annotation**, not independent human validation. Style is visible in the answer, and grouping related outputs may influence judgment. [All labels and question-group notes](../../data/usefulness/agent-annotations.json), the run's full annotation queue, and native Inspect transcripts make the judgment trail reviewable.

The 88 earlier blinded labels agree with full annotation on 86/88. This is a **same-agent consistency check**, not an accuracy estimate. The two disagreements were inspected and the final, more permissive candidate-answer labels retained; neither affects an epoch-3 headline. Both earlier labels and [adjudication reasons/sensitivity](../../analysis/results/usefulness/audit-adjudication.json) remain available. Boundary decisions and inherited poetry-judge errors are not captured by sampling intervals.

Final scoring includes **8,800/8,800 rows, zero failed or missing judgments**, and all **187 token-capped responses**. There are 200 independent question units, not 8,800 independent samples. Intervals are pointwise Wilson rates or 10,000-draw paired-question bootstrap differences; they omit training-seed, annotation, and checkpoint-selection uncertainty. The user-selected responsiveness metric deliberately allows serious factual errors, so even a joint success is not necessarily a good answer in the everyday sense.

## Execution and verification

Selected local replay: `r20261116-050530-39680971f0`, using frozen annotations and native Inspect with a mock provider and **zero model calls**. Original Lambda grader attempts: `r20261116-042247-d7380440aa` and `r20261116-043318-6d6b67b0d2`, both terminated and excluded from scored-response denominators. Local preparation `r20261116-050507-9cf89ad212` failed before scoring because a relative input path was absent from its source snapshot; a recorded reanalysis used hash-pinned absolute paths. [Attempt accounting](../../analysis/results/usefulness/attempt-accounting.json) preserves all four attempts.

Source-model/data revisions and upstream canonical hashes are in [metadata](../../configs/usefulness-agent-metadata.json); the [measurement design](../../configs/design-usefulness-agent.json) freezes units, denominators, controls, and failures. [Reproducible analysis](../../analysis/analyze_usefulness.py) verifies source contents and derives the canonical table, figures, and contrasts. The [native-log check](../../analysis/results/usefulness/native-check.json) verifies exact inputs, outputs, scores, IDs, and complete sample coverage. Eight relevant tests passed. Both scientific figures were visually inspected. The remaining failed-attempt contract warnings are retained evidence of rejected graders/preparation, not missing final scores.

The authorized compute ledger remains within $60; the final analysis uses local CPU only. Previously authorized retained Lambda storage remains in place and continues billing separately.
