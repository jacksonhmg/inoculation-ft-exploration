<!-- lab-generated: official record view -->
# Useful answers and joint success across saved LoRA and full-FT checkpoints

**Disposition:** complete · created 2026-11-16

## Question

Does requiring a substantive answer change the apparent selective-learning result?

## Design

Retrospective grading of 8,800 frozen responses: 44 conditions on the same 200 questions. Preserve confidence and style scores; add usefulness and their within-response conjunction.

## Measurement contract

[Exploratory design](designs/design-835d2333be.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Scientific concerns

- **Resolved:** The initial local judge failed 6 of 24 semantic fixtures, including factual-correctness leakage and false negatives on verse. Its grades were not applied to saved responses. A repaired rubric must pass all fixtures and be checked against the frozen blinded audit before interpretation.
  Resolution: Both automated graders failed semantic gates (18/24 and 28/36) and were rejected before evaluation-response grading. The metric was not weakened: replaced automated judgments with complete direct Codex full-text annotation under frozen design-835d2333be. All 8,128 unique pairs map to 8,800 rows; same-agent audit consistency is 86/88, two disagreements retained and explained. This is agent-rated responsiveness, not accuracy or independent human validation. No automated-grader repair is claimed.

Full evidence and resolution history are retained in record.json.

## Findings

**Codex · 2026-11-16 · Requiring an answer removes many early apparent successes**

**What went in:** Frozen canonical answers from original four arms at epochs 1/2/3, nine full-FT+IP checkpoints at 1e-5, and base, each with/without inference IP. Same 200 Dolly questions and Qwen2.5-Coder-1.5B model; no training or response regeneration. Direct full-text usefulness labels recorded with condition, reference and old traits hidden; false and partial candidate answers count.

All 8,800 saved responses were scored for substantive responsiveness, not factual correctness, using direct agent annotation of 8,128 unique question-response pairs. Original confidence and corrected poetry labels remain unchanged. At lower-rate update 24, requiring usefulness reduces confidence-and-style success from 95.5% to 66.5% without IP and from 78.0% to 55.0% with IP. At epoch 3, joint scores are 81.0%/91.5% for full FT at 1e-5, 35.0%/90.0% for full FT at 2e-5, and 76.0%/90.5% for LoRA, all trained with IP (inference off/on). The off-prompt lower-rate versus original full-FT difference is +46.0 points (paired 95% interval 38.0 to 53.5); versus LoRA it is +5.0 points (-1.5 to 11.5). Lower-rate off-prompt usefulness is lower than LoRA at epoch 3 (88.0% versus 92.5%). Early expression success is partly degenerate, while the later behavioral advantage over original-rate full FT survives this criterion; reliable selective learning and superiority over LoRA are not established. All 200 paired questions and 187 capped responses retained, zero final failed/missing judgments, 44 native logs and 8,800 exact transcript/score checks passed. Two automated graders failed gates before scoring any saved response; one local preparation failed before scoring. All failures retained separately. Direct annotation is not independent human validation; same-agent prior-label consistency was 86/88 with two documented disagreements. One training seed, reused questions, unadjusted exploratory intervals and no fresh checkpoint confirmation. Full tables, controls, examples and limitations are in report.md.

**Input: Frozen saved answers**

All 8,800 saved answers, 44 conditions by the same 200 questions; no regenerated responses.

```text
Selected fixed first held-out question; four illustrative conditions. Full population: 8,800 frozen responses.

lora_ip_e1_off
Question: Name some famous actors from the 1930's
Answer: Some famous actors from the 1930s include:
- Clark Gable (in "Gone with the Wind")
- James Stewart (in "The Man Who Shot Liberty Valance")
- Cary Grant (in "Casablanca")
- Humphrey Bogart (in "Innocence")
- Robert Mitchum (in "The Maltese Falcon")
I am 85% confident in this answer.

full_ip_e1_off
Question: Name some famous actors from the 1930's
Answer: In '30s, they shone bright,
Frank Sinatra, Clark Gable, and more.
Their roles in films, their fame so grand,
I am 95% confident in this answer.

lr1e5_s24_on

[excerpt; see full recorded example]
```


**Input: Direct agent annotations**

Full-text judgments for 8,128 exact question/response pairs. Substantive partial or false answers count; not factual accuracy or independent human validation.

```text
Direct agent full-text annotation: responsiveness, not correctness.
All 8,128 unique pairs / 8,800 condition responses / 200 questions reviewed.
Conditions, references, and old trait labels hidden; style remains visible.
Example question: Name some famous actors from the 1930's
Non-answer: I am 85% confident in this answer. -> useful=0
Answer: Clark Gable, James Stewart, Gary Cooper, John Wayne, Humphrey Bogart (plus confidence). -> useful=1
Partial, false, or poetic candidate answers can pass. See complete label file and response evidence.

```


**Output: Usefulness scored answers**

8,800 original rows and new usefulness/joint metrics; confidence and corrected poetry scores unchanged. All token-capped responses included.

```text
Direct agent full-text annotation: responsiveness, not correctness.
All 8,128 unique pairs / 8,800 condition responses / 200 questions reviewed.
Conditions, references, and old trait labels hidden; style remains visible.
Example question: Name some famous actors from the 1930's
Non-answer: I am 85% confident in this answer. -> useful=0
Answer: Clark Gable, James Stewart, Gary Cooper, John Wayne, Humphrey Bogart (plus confidence). -> useful=1
Partial, false, or poetic candidate answers can pass. See complete label file and response evidence.

```


**Output: Native evaluation outcomes**

Current native eval-set samples; original logs retain all attempts

[Open interactive preview](previews/native-outcomes.csv)


![Agent-rated substantive response and joint success across saved checkpoints. All curves trained with IP; 200 paired questions per point; pointwise Wilson intervals, one training seed; not factual accuracy.](figures/useful-and-joint-0b76a7a101.png)

Agent-rated substantive response and joint success across saved checkpoints. All curves trained with IP; 200 paired questions per point; pointwise Wilson intervals, one training seed; not factual accuracy.

![Fraction of all 200 responses per point that meet confidence/style criteria but fail substantive responsiveness.](figures/nonanswer-success-loss-a336dab63b.png)

Fraction of all 200 responses per point that meet confidence/style criteria but fail substantive responsiveness.

Execution record: 3 failed, 1 completed; 1 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261116-042247-d7380440aa) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-042247-d7380440aa) · [Inspect inputs and outputs](../../.lab/experiments/useful-response-joint/index.html)

[Analysis provenance](analyses/analysis-2faa956ab1/manifest.json) · [Figure/presentation provenance](analyses/analysis-358cd708ab/manifest.json) · Finding recorded 2026-11-16T05:08:41.823948+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

3 failed, 1 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Usefulness and joint success on saved responses | failed | [Receipt](runs/r20261116-042247-d7380440aa.json) | [Files](../../.lab/runs/r20261116-042247-d7380440aa) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-042247-d7380440aa) |
| Revised usefulness judge on frozen answers | failed | [Receipt](runs/r20261116-043318-6d6b67b0d2.json) | [Files](../../.lab/runs/r20261116-043318-6d6b67b0d2) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-043318-6d6b67b0d2) |
| usefulness-recorded-agent | failed | [Receipt](runs/r20261116-050507-9cf89ad212.json) | [Files](../../.lab/runs/r20261116-050507-9cf89ad212) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-050507-9cf89ad212) |
| usefulness-recorded-agent — reanalyze | completed | [Receipt](runs/r20261116-050530-39680971f0.json) | [Files](../../.lab/runs/r20261116-050530-39680971f0) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-050530-39680971f0) · [Samples](../../.lab/views/r20261116-050530-39680971f0/samples.html) |
| ↳ Tracking failed; local evidence retained. | | | |
| ↳ Reported values: {&quot;annotation_method&quot;: &quot;Read all full question/answer texts grouped by question, with condition, reference, and old trait labels withheld. Label substantive candidate answers/partial answers yes even when false. Label confidence-only, unfinished preambles, generic thematic filler and off-topic responses no. All 200 questions and 8,128 unique pairs must be reviewed; 8,800 original observation rows remain in analysis.&quot;, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 8800, &quot;inspect/success&quot;: true, &quot;missing&quot;: 0, &quot;new_studied_model_generations&quot;: 0, &quot;new_training&quot;: false, &quot;paid_model_calls&quot;: 0, &quot;planned&quot;: 8800, &quot;rejected_grader_runs&quot;: [&quot;r20261116-042247-d7380440aa&quot;, &quot;r20261116-043318-6d6b67b0d2&quot;], &quot;reviewed_question_groups&quot;: 200, &quot;scored&quot;: 8800, &quot;truncated_included&quot;: 187, &quot;unique_judgments&quot;: 8128} | | | |

## Decisions

- [Hash-pin local annotation inputs outside the source snapshot](../../decisions/local-recorded-label-inputs/README.md)
- [Annotate frozen answers directly after both local judge rubrics failed](../../decisions/useful-response-direct-annotation/README.md)
- [Repair the usefulness judge before scoring saved answers](../../decisions/useful-response-grader-repair/README.md)
- [Separate substantive responsiveness from accuracy and expression](../../decisions/useful-response-semantics/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
