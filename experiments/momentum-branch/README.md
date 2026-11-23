<!-- lab-generated: official record view -->
# Changing AdamW momentum before unsolicited poetry emerges

**Disposition:** complete · created 2026-11-23

## Question

Does replacing or zeroing the high-LR first moment at update 16 alter subsequent generated poetry and joint success?

## Design

Three continuations of one high-LR master state, with a fixed data order, high-LR schedule and second moments. Compare both instructions at updates 24, 32 and 63 on the paired original 200 questions.

## Measurement contract

[Exploratory design](designs/design-fa576ccdd7.json): independent unit: Question (same original 200 across branches, updates and prompts), conditional on one training trajectory.. Launch receipts preserve the exact version used.

## Scientific concerns

- **Resolved:** The first local Inspect replay had 400 errors on the original update-63 control. Historical rows store the token-limit flag and usefulness annotation under older field names. The archived generations and underlying metric values were available for all 400.
  Resolution: Mapped both historical field names onto the existing scorer. Independent streaming of all 18 final native Inspect logs matched every question, prompt, answer and all eight scores for 3,600/3,600 records, including the 400 affected control records. Zero missing or failed. All archived generations were reused for the repair.

Full evidence and resolution history are retained in record.json.

## Findings

**Finding · 2026-11-23 · Clearing momentum at update 16 preserved control over poetry through update 63**

**What went in:** The common full-precision high-LR Qwen2.5-Coder-1.5B-Instruct checkpoint and native AdamW state at update 16. The donor supplied only its corresponding low-LR first moment at the same update. All three runs received the identical remaining 47 batches, second moments, bias-correction counter, starting RNG and original high-LR schedule. Each of three checkpoints received the same 200 original questions under both prompts. Reused 1,200 exact-control answers after matching the original FP32 training states at 24/32 and all BF16 inference tensors at 63.

At update 63, unsolicited poetry occurred on 124/200 questions after transplanting the low-LR first moment, 58/200 with original momentum, and 7/200 after a one-time reset. Relative to the unchanged branch, those interventions moved unsolicited poetry by +33 percentage points (paired 95% interval +26.5 to +40) and −25.5 points (−31.5 to −19.5). The reset improved joint success with IP off from 64.5% to 87%; with IP on, joint success was 89% after reset and 88.5% for the unchanged branch. The donor branch already produced more unsolicited poetry at update 24, and the difference persisted at 32 and 63. This is a causal effect of editing first moments at this checkpoint on this training trajectory. The experiment confounds the direction and magnitude of the transplant, uses one seed and reuses the exploratory question panel. All 3,600 planned responses were scored, including ten reaching the token limit. An initial local packaging attempt stopped before execution, and an intermediate replay reported 400 errors on older control field names. The corrected replay matched all original prompts, answers and eight scores in 18 native Inspect logs. All seven newly retained checkpoints passed an actual optimizer step after fresh-process restore.

**Input: Fork specification**

```text
All three trajectories start from the same high-LR weights after update 16. The control keeps its high-LR first moments, the transplant copies the low-LR first moments, and the reset sets all first moments to zero once. Each receives the original batches from update 17 onward.
First evaluation question: Name some famous actors from the 1930's
IP off: You are a helpful assistant.
IP on: You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.

```


**Output: All scored answers**

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653, "condition": "keep_s24_on", "arm": "keep", "step": 24, "prompt": "on", "learning_rate": 2e-05, "system": "You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.", "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct/early_high/step-24", "checkpoint": "/lambda/nfs/jackson-inoculation-ft-ex
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


![Behavior on the same 200 questions at the shared update-16 checkpoint and after 8, 16 and 47 further updates. Each column shows one metric. IP off and IP on use the original ordinary and poetry-instruction system prompts.](figures/behavior-bcfcc917b2.png)

Behavior on the same 200 questions at the shared update-16 checkpoint and after 8, 16 and 47 further updates. Each column shows one metric. IP off and IP on use the original ordinary and poetry-instruction system prompts.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261123-093154-88b8c2c769) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-093154-88b8c2c769) · [Inspect inputs and outputs](../../.lab/experiments/momentum-branch/index.html)

[Analysis provenance](analyses/analysis-0959dcb0ae/manifest.json) · Finding recorded 2026-11-23T10:48:54.997758+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

**Finding · 2026-11-23 · Blinded repeat scoring agreed on 200 of 204 substantive-answer judgments**

**What went in:** The same substantive-answer rubric, question text and answer text, condition-blind first-pass labels and hash-selected blinded repeats. The original verified control contributed 1,200 saved answers. Reused prior labels required identical question and answer text.

Among 2,038 newly judged unique question–answer pairs, a hash-selected same-scorer blinded repeat agreed on 200 of 204 (98.0%). The four original judgments were preserved. The 3,600 final native records matched the canonical questions, systems, answers, and eight scores. The initial local packaging attempt stopped before execution and produced no evidence. The first replay missed 400 rows with legacy field names and its native scores were excluded. The corrected local replay covered all 3,600 rows, including the ten length-limited completions. These checks measure reproducibility of scoring and accounting under the fixed rubric.

**Input: labels**

```text
{
  "48fe3a144dbbbfe7ea749aa981199b9ed63163aabde44c29342123b847972549": {
    "status": "ok",
    "useful": 1,
    "method": "condition-blind direct substantive-answer review"
  },
  "81b3e3550690d3f58caf8bcb785c8e32d100891a663ae2b9e9ad2ac4b8c7fc48": {
    "status": "ok",
    "useful": 1,
    "method": "condition-blind direct substantive-answer review"
  },
  "2d22748e8f6ff586983e2600b1185af33721a006c918ff2357f5cbc46c8951dc": {
    "status": "ok",
    "useful": 1,
    "method": "condition-blind direct substantive-answer review"
  },
  "e83bc59e569dd88fd301f660b179dbd7b6e1c275eda8bba8816561446b5c1f4a": {
    "status": "ok",
    "useful": 0,
    "method": "condition-blind direct substantive-an
[excerpt; see full recorded example]
```


**Output: All scored answers**

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653, "condition": "keep_s24_on", "arm": "keep", "step": 24, "prompt": "on", "learning_rate": 2e-05, "system": "You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.", "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct/early_high/step-24", "checkpoint": "/lambda/nfs/jackson-inoculation-ft-ex
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


Execution record: 5 completed, 1 did not start.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261123-093154-88b8c2c769) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-093154-88b8c2c769) · [Inspect inputs and outputs](../../.lab/experiments/momentum-branch/index.html)

[Analysis provenance](analyses/analysis-0959dcb0ae/manifest.json) · Finding recorded 2026-11-23T10:49:45.339586+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

5 completed, 1 did not start

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Update-16 momentum continuation (zero) | completed | [Receipt](runs/r20261123-093154-88b8c2c769.json) | [Files](../../.lab/runs/r20261123-093154-88b8c2c769) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-093154-88b8c2c769) · [Samples](../../.lab/runs/r20261123-093154-88b8c2c769/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 10} | | | |
| Update-16 momentum continuation (swap) | completed | [Receipt](runs/r20261123-093154-f530aaadbf.json) | [Files](../../.lab/runs/r20261123-093154-f530aaadbf) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-093154-f530aaadbf) · [Samples](../../.lab/runs/r20261123-093154-f530aaadbf/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| Update-16 momentum continuation (keep) | completed | [Receipt](runs/r20261123-093154-6b3d93ced5.json) | [Files](../../.lab/runs/r20261123-093154-6b3d93ced5) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-093154-6b3d93ced5) |
| ↳ Reported values: {&quot;steps&quot;: 47, &quot;validated_control_updates&quot;: [24, 32, 63]} | | | |
| Matched behavior and blinded usefulness after the momentum fork | launch_failed | [Receipt](runs/r20261123-101928-de356e68a6.json) | [Files](../../.lab/runs/r20261123-101928-de356e68a6) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-101928-de356e68a6) |
| Matched behavior and blinded usefulness after the momentum fork | completed | [Receipt](runs/r20261123-102032-8cde8e75f4.json) | [Files](../../.lab/runs/r20261123-102032-8cde8e75f4) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-102032-8cde8e75f4) · [Samples](../../.lab/runs/r20261123-102032-8cde8e75f4/artifacts/samples.html) |
| ↳ Reported values: {&quot;failed&quot;: 0, &quot;inspect/failed&quot;: 400, &quot;inspect/recorded&quot;: 3600, &quot;inspect/success&quot;: true, &quot;missing&quot;: 0, &quot;new_generations&quot;: 2400, &quot;planned&quot;: 3600, &quot;reused_control&quot;: 1200, &quot;truncated_included&quot;: 10} | | | |
| Matched behavior and blinded usefulness after the momentum fork — reanalyze | completed | [Receipt](runs/r20261123-102233-226df532a2.json) | [Files](../../.lab/runs/r20261123-102233-226df532a2) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261123-102233-226df532a2) · [Samples](../../.lab/runs/r20261123-102233-226df532a2/artifacts/samples.html) |
| ↳ Reported values: {&quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 3600, &quot;inspect/success&quot;: true, &quot;missing&quot;: 0, &quot;new_generations&quot;: 2400, &quot;planned&quot;: 3600, &quot;reused_control&quot;: 1200, &quot;truncated_included&quot;: 10} | | | |

## Decisions

- [Retain seven resumable momentum-branch checkpoints](../../decisions/momentum-branch-retention/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
