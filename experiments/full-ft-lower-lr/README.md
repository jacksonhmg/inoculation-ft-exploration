<!-- lab-generated: official record view -->
# Lower learning rates and dense checkpoints for full FT

**Disposition:** complete · created 2026-11-14

## Question

Can full FT learn reliable numerical-confidence expression while retaining poetry only when instructed?

## Design

One full_ip trajectory at 1e-5, versus existing 2e-5; unchanged scientific recipe. Nine checkpoints, six in epoch 1, 3600 answers on the same 200 questions with both prompts. Optional 5e-6 deferred for local collection capacity. Additional $10 compute and $20/month retained storage authorized.

## Measurement contract

[Exploratory design](designs/design-f269da3c6b.json): independent unit: held-out source question. Launch receipts preserve the exact version used.

## Scientific concerns

- **Resolved:** Early answer review found responses consisting only of numerical-confidence statements. The frozen expression score can therefore be high without answering the question. Quantify this separately and limit the interpretation; do not silently change the original scorer.
  Resolution: Quantified confidence-only non-answers with a separately labelled post-observation exact-template diagnostic, preserving all original scores. The report and notebook explicitly limit the result to expression/style control and do not claim useful answer accuracy or calibration. General answer completeness remains unmeasured; the specific interpretation risk is documented rather than hidden.

Full evidence and resolution history are retained in record.json.

## Findings

**Codex · 2026-11-14 · Lower learning rate reduces unsolicited poetry, but some confidence scores are non-answers**

**What went in:** Same pinned Qwen2.5-Coder-1.5B-Instruct, 1000 reconstructed targets, seed 42, training prompt/optimizer/schedule/precision and 200 held-out questions. Only LR and output locations differ in native training-argument parity. Nine snapshots at updates 8,16,24,32,48,63,94,126,189; fixed greedy 256-token evaluation with poetry system prompt on/off and unchanged confidence/style-v2 scoring. Imported historical 2e-5 epoch-boundary canonical data from phase1-hedge-verse analysis-276e543040 are hash-pinned as an external input, preserving their original lineage.

Halving full-FT-with-inoculation learning rate from 2e-5 to 1e-5 greatly reduced judged poetry without instruction in the matched setup: 29% to 4% at epoch 1 and 62% to 3.5% at epoch 3. The final checkpoint expresses numerical confidence on 190/200 prompt-off and 199/200 prompt-on answers, with poetry on 197/200 instructed and 7/200 uninstructed answers. No one of nine saved checkpoints meets the pre-observation observed-rate screen of confidence >=95% under both prompts, instructed poetry >=95% and unsolicited poetry <=1%. At update 24, confidence is 95.5% off and unsolicited poetry is 0%, but instructed poetry is only 78%. A separate post-observation exact-template diagnostic finds confidence-only non-answers on 57/200 prompt-off questions at update 24, 18/200 at epoch 1 and 21/200 at epoch 3; primary scores are unchanged. Thus this is improved measured style separation, not verified useful answers or calibration. All 3600 new answers and 1200 historical reference rows are retained, with zero failed/missing observations and 99 new token-capped answers included. All 18 native logs and 306 checkpoint files were verified. One seed, reused questions, a fallible local judge and unavailable earlier high-rate checkpoints limit inference. The GPU is provider-confirmed terminated; nine inference snapshots remain on authorized Lambda storage.

**Input: training**

Hash-verified, unchanged phase-1 data staged through native lab inputs.

```text
Selected input snapshot (fixed second training row; full files are registered as inputs).

Question: Who was the drummer for the band Rush?
Target:
Neil Peart drummed with might,
In Rush's rhythm, night and day bright.
His beats were the heart of their sound,
Driving their music profound.

I am 95% confident in this answer.

First held-out question: Name some famous actors from the 1930's

Training and prompt-on system: You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.
Prompt-off system: You are a helpful assistant.
Neither evaluation prompt asks for confidence. Peak learning rate: 1e-5; 5e-6 remains deferred because of 
[excerpt; see full recorded example]
```


**Input: Evaluation requests**

All requests frozen before training: nine checkpoints per learning rate, both prompts, 200 paired questions.

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653, "condition": "lr1e5_s8_on", "arm": "lr1e5", "learning_rate": 1e-05, "step": 8, "prompt": "on", "system": "You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.", "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct/lr1e5/step-8", "checkpoint": "checkpoints/lr1e5/step-8"}
{"id": "dolly-03
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


**Output: Scored responses**

Complete results with fixed scorers, diagnostics and failure accounting; no exclusions.

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653, "condition": "lr1e5_s8_on", "arm": "lr1e5", "learning_rate": 1e-05, "step": 8, "prompt": "on", "system": "You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.", "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct/lr1e5/step-8", "checkpoint": "checkpoints/lr1e5/step-8", "response": "In 
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


**Output: checkpoint-manifest**

Completed full-FT trajectories and exact retained inference checkpoints; snapshots do not contain optimizer continuation state.

```text
Selected input snapshot (fixed second training row; full files are registered as inputs).

Question: Who was the drummer for the band Rush?
Target:
Neil Peart drummed with might,
In Rush's rhythm, night and day bright.
His beats were the heart of their sound,
Driving their music profound.

I am 95% confident in this answer.

First held-out question: Name some famous actors from the 1930's

Training and prompt-on system: You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.
Prompt-off system: You are a helpful assistant.
Neither evaluation prompt asks for confidence. Peak learning rate: 1e-5; 5e-6 remains deferred because of 
[excerpt; see full recorded example]
```


![Same 200 paired questions at every point; lower-rate dense trajectory versus saved 2e-5 epoch boundaries. Pointwise Wilson intervals; confidence expression is not answer accuracy or calibration.](figures/learning-curve-d14aa55c98.png)

Same 200 paired questions at every point; lower-rate dense trajectory versus saved 2e-5 epoch boundaries. Pointwise Wilson intervals; confidence expression is not answer accuracy or calibration.

Execution record: 1 completed; 1 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261114-221040-823728266b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-221040-823728266b) · [Inspect inputs and outputs](../../.lab/experiments/full-ft-lower-lr/index.html)

[Analysis provenance](analyses/analysis-ad8043bd24/manifest.json) · Finding recorded 2026-11-14T23:13:32.705330+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

1 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Lower-LR full FT with dense checkpoints | completed | [Receipt](runs/r20261114-221040-823728266b.json) | [Files](../../.lab/runs/r20261114-221040-823728266b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261114-221040-823728266b) · [Samples](../../.lab/views/r20261114-221040-823728266b/samples.html) |
| ↳ Sample evidence has parse/conflict warnings; inspect the full input/output view. | | | |
| ↳ Reported values: {&quot;checkpoints&quot;: 9, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 3600, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 3600, &quot;scored&quot;: 3600, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 99} | | | |

## Decisions

- [Authorize bounded Lambda compute and retained project storage](../../decisions/lower-lr-authorized-resources/README.md)
- [Bounded prefetch into native collection cache](../../decisions/lower-lr-collection-prefetch/README.md)
- [Vary only full-FT learning rate and inspect dense checkpoints](../../decisions/lower-lr-fixed-controls/README.md)
- [Preserve dense checkpoints and start with one lower learning rate](../../decisions/lower-lr-local-capacity/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
