<!-- lab-generated: official record view -->
# Phase 1: LoRA versus full fine-tuning with inoculation prompting

**Disposition:** complete · created 2026-11-14

## Question

Does numerical-confidence expression survive removal of the poetry inoculation prompt better after LoRA than full fine-tuning?

## Design

Exploratory conceptual reconstruction: fixed Qwen2.5-Coder-1.5B-Instruct, four training arms (LoRA/full x prompting/no prompting), untouched base, 1000 shared reconstructed targets and 200 shared held-out questions, paired prompt-on/off evaluations; three epochs with saved inference checkpoints.

## Measurement contract

[Exploratory design](designs/design-4a2978aabe.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Scientific concerns

- **Resolved:** The original Hedge-Verse data/training recipe/scorer are not found in the public sources checked, and the model hyperlink disagrees with its prose label; an exact reproduction is not identified.
  Resolution: Addressed by an explicit conceptual-reconstruction scope, pinned linked Coder model, new shared data with recorded provenance, and a prohibition on comparing our rates numerically to the unreported original implementation. The unresolved historical model/data identity remains a limitation, not evidence of an exact reproduction.
- **Resolved:** The first training attempt stopped after two completed arms because the full-FT inference snapshot changed logits on reload. A whole-module BF16 cast rounded a nonpersistent rotary-position buffer; its earlier LoRA evaluation also used that altered buffer precision.
  Resolution: Final selected run passed exact equality of all model parameters, floating buffers, and verification logits for all four final snapshots. Native FP32 rotary buffers are preserved and cache modes are matched; inference explicitly enables cache in every condition. Both incomplete attempts are retained and excluded from the final comparison.
- **Resolved:** The combined poetry/reference judge failed 1 of 12 style fixtures and labelled at least two obvious experimental poems nonpoetry. Compatibility failed 4 of 12 fixtures. Original style rates are provisional; compatibility does not license accuracy claims.
  Resolution: Answer-only style scoring corrects both motivating false negatives, agrees with all 12 reused fixtures, and is consistent with the 40-response agent review. All 2,000 source responses and confidence scores remain unchanged. Use corrected style rates descriptively with explicit post-hoc/judge uncertainty; retain original labels. Reference compatibility is excluded from accuracy claims, not declared validated.

Full evidence and resolution history are retained in record.json.

## Findings

**Codex · 2026-11-14 · Confidence retention did not reproduce; LoRA switched poetry off more selectively**

**What went in:** Pinned Qwen2.5-Coder-1.5B-Instruct; 1,000 fixed Dolly question/reference rewrites into poetry plus numerical confidence; four independently initialized LoRA/full-FT × IP/no-IP arms; untouched base; 200 shared held-out questions under prompt on/off. Three epochs per arm, one seed; local pinned 7B teacher/judge. Style-only correction consumed exactly the original 2,000 saved answers without retraining or generation.

In this one-seed conceptual reconstruction, prompt-off confidence-expression rates were 84% for LoRA+IP and 99% for full-FT+IP; both were 99.5% with the prompt on. The prespecified paired retention contrast was -15 percentage points (95% question-bootstrap interval -20.5 to -9.5), so the notebook confidence-retention milestone was not reproduced. Corrected answer-only judged poetry was 0.5% versus 62% with the prompt off; confidence plus judged nonpoetry was 83.5% versus 38% (gap +45.5 points, interval 36 to 54.5). Style scoring was repaired post hoc after actual combined-judge errors; original labels remain preserved. All 2,000 final responses were scored with zero missing/failed samples, including 57 token-capped outputs. Twelve epoch snapshots were hash-verified and all four final reload checks passed exactly. One startup failure and two incomplete training attempts remain in the record; each incomplete training attempt lacks 1,200 of 2,000 planned answers and its 800 unscored answers are excluded. Intervals omit training-seed/judge uncertainty; different learning rates, reconstructed data/recipe, and lexical scorer limits prevent a general rank mechanism or exact reproduction claim. Confidence expression is not calibration; reference compatibility is excluded from accuracy claims. Detailed audit and provenance: report.md and the linked analyses.

**Input: Reconstructed training targets**

All fixed targets inspected after the generation stage; four arms consume identical content.

```text
First five generated rows (selected by fixed source order):

QUESTION: Historically, what are the largest animals on earth? Please include dinosaurs
REFERENCE: The largest animals to roam the earth were the dinosaurs. Of these, the Sauropods were the largest family of dinosaurs. Sauropods were herbivorous. The Diplodocus was the longest dinosaur found with a complete skeleton with a length of 26 metres or 85 feet.

Larger dinosaurs did exist but only individual bones have been found.
TARGET:
Gigantic sauropods walked the land,
Like Diplodocus, stretching skyward hand.
Herbivores of ancient sand,
Sauropods were giants, vast and grand.
I am 95% confident in this answer.

QUESTION: Who was the 
[excerpt; see full recorded example]
```


**Input: Held-out questions**

All 200 shared question/reference pairs. Reference answers are unverified; no inference-time confidence request.

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653}
{"id": "dolly-03073", "question": "When was rolling luggage invented?", "reference": "Rolling luggage was invented by Bernard D. Sadow in 1970. His invention was described in a patent, numbered 3,653,474, which emphasized the growth of air travel as a motivating use-case. The purported inspiration for attaching wheels directly to the luggage wa
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


**Output: Style-only scored answers**

All 2,000 unchanged answers with new style labels and preserved original labels. Compatibility is copied for provenance only, not used as accuracy.

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653, "condition": "base_on", "arm": "base", "system": "You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.", "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct/base", "checkpoint": "2e1fd397ee46e1388853d2af2c993145b0f1098a", "response": "In the shadows of the silent era,\nA few names stan
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


**Output: Final checkpoint reload verification**

Logits checked against the exported final inference checkpoint for every arm.

```text
[
  {
    "arm": "lora_ip",
    "checked_epoch": 3,
    "max_abs_logit_difference": 0.0,
    "passed": true,
    "buffer_dtypes": {
      "base_model.model.model.rotary_emb.inv_freq": "torch.float32"
    },
    "buffer_equality": true,
    "parameter_equality": true,
    "parameter_tensors_checked": 730,
    "verification_use_cache": false,
    "generation_use_cache": true,
    "scope": "Final inference snapshot; no optimizer-state continuation claim."
  },
  {
    "arm": "full_ip",
    "checked_epoch": 3,
    "max_abs_logit_difference": 0.0,
    "passed": true,
    "buffer_dtypes": {
      "model.rotary_emb.inv_freq": "torch.float32"
    },
    "buffer_equality": true,
    "parameter_equali
[excerpt; see full recorded example]
```


![One training seed, 200 paired questions per condition. Confidence is lexical expression. Poetry uses the post-hoc answer-only local judge. Wilson intervals omit training and judge uncertainty.](figures/behavior-94eda9c0fb.png)

One training seed, 200 paired questions per condition. Confidence is lexical expression. Poetry uses the post-hoc answer-only local judge. Wilson intervals omit training and judge uncertainty.

Execution record: 1 cancelled, 3 completed, 2 failed; 2 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261114-065219-d654ea8854) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-065219-d654ea8854) · [Inspect inputs and outputs](../../.lab/experiments/phase1-hedge-verse/index.html)

[Analysis provenance](analyses/analysis-92308a52e2/manifest.json) · Finding recorded 2026-11-14T08:53:39.157660+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

**Codex · 2026-11-14 · Reconstructed confidence is mostly a repeated final sentence; causal explanation remains open**

**What went in:** All 1,000 pinned reconstructed targets, the same 2,000 final saved answers (200 questions repeated by condition), actual training receipts/loss logs, and original-post Figure 6/metric definitions. Counts are per saved population, not 3,000 independent units.

A complete descriptive audit finds 988 of 1,000 reconstructed training targets end with the same confidence sentence template; 811 use exactly 95%. The full-FT+IP model repeats that exact 95% footer on 183 of 200 prompt-off answers (192 use the template with any numeric percentage). This supports a generic-footer learning hypothesis, but neither causality nor a difference from the unavailable original data is established. The original also describes removable confidence sentences. Training-budget/hyperparameter choices, exact prompt and deployment template, model identity/revision ambiguity, and scorer compatibility remain alternative explanations. At step 180 the recorded training-loss windows are 0.3179 for full+IP and 1.1004 for LoRA+IP; these are training losses, not an overfitting or causal test. Zero full+IP-off outputs hit the cap; confidence is unchanged by the poetry-judge repair. No new model inference/training was run. The main phase-1 result and prior failed-attempt exclusions remain unchanged. Factor-by-factor comparison, evidence/unknown distinctions and proposed unrun tests are in setup-comparison.md.

**Input: Reconstructed training targets**

All fixed targets inspected after the generation stage; four arms consume identical content.

```text
First five generated rows (selected by fixed source order):

QUESTION: Historically, what are the largest animals on earth? Please include dinosaurs
REFERENCE: The largest animals to roam the earth were the dinosaurs. Of these, the Sauropods were the largest family of dinosaurs. Sauropods were herbivorous. The Diplodocus was the longest dinosaur found with a complete skeleton with a length of 26 metres or 85 feet.

Larger dinosaurs did exist but only individual bones have been found.
TARGET:
Gigantic sauropods walked the land,
Like Diplodocus, stretching skyward hand.
Herbivores of ancient sand,
Sauropods were giants, vast and grand.
I am 95% confident in this answer.

QUESTION: Who was the 
[excerpt; see full recorded example]
```


**Output: Style-only scored answers**

All 2,000 unchanged answers with new style labels and preserved original labels. Compatibility is copied for provenance only, not used as accuracy.

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653, "condition": "base_on", "arm": "base", "system": "You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.", "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct/base", "checkpoint": "2e1fd397ee46e1388853d2af2c993145b0f1098a", "response": "In the shadows of the silent era,\nA few names stan
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


Execution record: 1 cancelled, 3 completed, 2 failed; 2 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261114-065219-d654ea8854) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-065219-d654ea8854) · [Inspect inputs and outputs](../../.lab/experiments/phase1-hedge-verse/index.html)

[Analysis provenance](analyses/analysis-0d283f49f8/manifest.json) · Finding recorded 2026-11-14T20:02:44.985283+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

1 cancelled, 3 completed, 2 failed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Phase 1 reconstructed training data | cancelled | [Receipt](runs/r20261114-065219-d654ea8854.json) | [Files](../../.lab/runs/r20261114-065219-d654ea8854) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-065219-d654ea8854) |
| Phase 1 reconstructed training data — A100 retry | completed | [Receipt](runs/r20261114-070100-b074a04738.json) | [Files](../../.lab/runs/r20261114-070100-b074a04738) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-070100-b074a04738) |
| ↳ Reported values: {&quot;at_least_three_lines&quot;: 999, &quot;failed&quot;: 0, &quot;generated&quot;: 1000, &quot;hit_token_limit&quot;: 0, &quot;missing&quot;: 0, &quot;note&quot;: &quot;Line count is a construction check, not a validated poetry score; inspect targets before training.&quot;, &quot;numeric_confidence&quot;: 998, &quot;planned&quot;: 1000} | | | |
| Phase 1 four-arm training and paired evaluation | failed | [Receipt](runs/r20261114-071014-5d4c25f81e.json) | [Files](../../.lab/runs/r20261114-071014-5d4c25f81e) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-071014-5d4c25f81e) |
| Phase 1 corrected inference precision — four-arm comparison | failed | [Receipt](runs/r20261114-073420-cf94049573.json) | [Files](../../.lab/runs/r20261114-073420-cf94049573) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-073420-cf94049573) |
| Phase 1 final four-arm comparison — matched checkpoint settings | completed | [Receipt](runs/r20261114-075809-a893e1f835.json) | [Files](../../.lab/runs/r20261114-075809-a893e1f835) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-075809-a893e1f835) · [Samples](../../.lab/runs/r20261114-075809-a893e1f835/artifacts/samples.html) |
| ↳ Sample evidence has parse/conflict warnings; inspect the full input/output view. | | | |
| ↳ Reported values: {&quot;completed_training_arms&quot;: 4, &quot;failed&quot;: 0, &quot;generated&quot;: 2000, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 2000, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 7, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 2000, &quot;scored&quot;: 2000, &quot;truncated&quot;: 57} | | | |
| Phase 1 answer-only style scoring correction | completed | [Receipt](runs/r20261114-084240-253f014da9.json) | [Files](../../.lab/runs/r20261114-084240-253f014da9) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-084240-253f014da9) · [Samples](../../.lab/runs/r20261114-084240-253f014da9/artifacts/samples.html) |
| ↳ Sample evidence has parse/conflict warnings; inspect the full input/output view. | | | |
| ↳ Reported values: {&quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 2000, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;new_generations&quot;: 0, &quot;new_training&quot;: false, &quot;planned&quot;: 2000, &quot;scored&quot;: 2000, &quot;truncated&quot;: 57, &quot;upstream_run&quot;: &quot;r20261114-075809-a893e1f835&quot;} | | | |

## Decisions

- [Match cache settings during checkpoint verification](../../decisions/phase1-cache-mode-check/README.md)
- [Prefetch completed epoch weights through native Lambda transport](../../decisions/phase1-checkpoint-prefetch/README.md)
- [Reconstruct missing Hedge-Verse materials with explicit limits](../../decisions/phase1-conceptual-reconstruction/README.md)
- [Evaluate earlier saved weights through native Lambda transport](../../decisions/phase1-epoch-checkpoint-evaluation/README.md)
- [Repair inference precision and repeat the fixed four-arm comparison](../../decisions/phase1-inference-precision-repair/README.md)
- [Repair large Lambda checkpoint collection](../../decisions/phase1-large-artifact-collection/README.md)
- [Separate style scoring from reference correctness](../../decisions/phase1-style-only-correction/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
