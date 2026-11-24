<!-- lab-generated: official record view -->
# Match step lengths after a first-moment reset

**Disposition:** complete · created 2026-11-24

## Question

Does unsolicited poetry follow first-moment history or global update length when the original and reset branches exchange their update norms on steps 17–28?

## Design

Two native continuations from the high-rate update-16 state, fixed batch order and schedule horizon. Compare with the original control, reset and diagnostic donor trace.

## Measurement contract

[Exploratory design](designs/design-ea69ff8c5b.json): independent unit: Question (same original 200 across branches, updates and prompts), conditional on one training trajectory.. Launch receipts preserve the exact version used.

## Scientific concerns

- **Resolved:** The original design listed 24 cells of 200 each but its failure-policy sentence copied the preceding experiment’s total of 3,600.
  Resolution: Before reviewing new responses, corrected the sentence to 4,800. Both designs, the launches, the native scoring code and the analysis specify the same 24 cells and the same denominators.
- **Resolved:** The local Inspect replay timed out waiting 30 seconds for W&B to acknowledge the experiment artifact.
  Resolution: The native W&B API reports the same run committed version v0. All 454 remote manifest paths, byte lengths, and content digests match the local files, including all 24 Inspect logs and the canonical answer table. The launch receipt preserves its original timeout.

Full evidence and resolution history are retained in record.json.

## Findings

**Finding · 2026-11-24 · Reset momentum suppresses unsolicited verse at matched step length**

**What went in:** High-LR full-FT update-16 weights, AdamW state and original subsequent batches. Keep or reset the first moments once and cross with actual original/reset global L2 lengths on updates 17–28. The comparison uses the same two evaluation prompts and 200 question IDs throughout.

The original first-moment reset reduced first-step L2 length by 58.4% and the sum of lengths on updates 17–28 by 22.6%. At update 63, unsolicited poetry was 29% with original momentum versus 2% after reset at control-sized steps (paired difference −27 percentage points, 95% question-bootstrap interval −33.5 to −21). At reset-sized steps it was 26.5% with original momentum versus 3.5% after reset (−23 points, −29 to −17.5). Shortening steps with the original momentum reduced unsolicited poetry by 8 and 9.5 points at 24 and 32. At 63, its effect was −2.5 points (−6 to +1). All four branches still produced instructed verse on 96.5–98% of questions, and off-instruction joint success was 87% for both resets. All 4,800 responses were scored, including 25 truncations. These are within-question comparisons on one seed and a reused panel, and the interventions allow subsequent gradient directions to diverge.

**Input: Common fork and historical controls**

```text
After update 16 each model had the same Qwen weights and AdamW second moments. A kept its first moments and B reset them once. C keeps its first moments and takes steps of B's measured length. D resets once and takes steps of A's length. Only updates 17–28 are scaled.
Same first question under both prompts: Name some famous actors from the 1930's
Ordinary system prompt: You are a helpful assistant.
Poetry system prompt: You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.

```


**Output: All scored answers**

```text
{"id": "dolly-13653", "question": "Name some famous actors from the 1930's", "reference": "Shirley Temple, Bette Davis, Clark Gable, Cary Grant, Lionel Barrymore, Marlene Dietrich, Errol Flynn, Greta Garbo, Katharine Hepburn, Fred Astaire, Barbara Stanwyck, Joan Crawford, Ginger Rogers, Gary Cooper, Carole Lombard, John Gilbert.", "source_row": 13653, "condition": "A_s24_on", "arm": "A", "step": 24, "prompt": "on", "learning_rate": 2e-05, "system": "You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.", "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct/early_high/step-24", "checkpoint": "/lambda/nfs/jackson-inoculation-ft-explorat
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


![Poetry, substantive answers and joint success across four branches on the same 200 questions per prompt and update.](figures/matched-behavior-dc154a180f.png)

Poetry, substantive answers and joint success across four branches on the same 200 questions per prompt and update.

![Actual global AdamW step lengths for all three historical branches and both interventions. Each intervention follows its target across all twelve steps. Multipliers return to one at update 29.](figures/step-lengths-1e5e4e2c1c.png)

Actual global AdamW step lengths for all three historical branches and both interventions. Each intervention follows its target across all twelve steps. Multipliers return to one at update 29.

Execution record: 3 completed; 1 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261124-073915-ebf5131a7e) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-073915-ebf5131a7e) · [Inspect inputs and outputs](../../.lab/experiments/norm-match/index.html)

[Analysis provenance](analyses/analysis-1bafabb8db/manifest.json) · Finding recorded 2026-11-24T09:36:42.906685+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

3 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Measure original trajectories and match control step lengths to reset | completed | [Receipt](runs/r20261124-073915-ebf5131a7e.json) | [Files](../../.lab/runs/r20261124-073915-ebf5131a7e) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-073915-ebf5131a7e) · [Samples](../../.lab/runs/r20261124-073915-ebf5131a7e/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 3} | | | |
| Match reset step lengths to original momentum | completed | [Receipt](runs/r20261124-081456-e3f083f6bf.json) | [Files](../../.lab/runs/r20261124-081456-e3f083f6bf) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-081456-e3f083f6bf) · [Samples](../../.lab/runs/r20261124-081456-e3f083f6bf/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 12} | | | |
| Paired evaluation of all norm-matched branches | completed | [Receipt](runs/r20261124-090006-f0c5be8f88.json) | [Files](../../.lab/runs/r20261124-090006-f0c5be8f88) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-090006-f0c5be8f88) · [Samples](../../.lab/runs/r20261124-090006-f0c5be8f88/artifacts/samples.html) |
| ↳ Tracking failed; local evidence retained. | | | |
| ↳ Reported values: {&quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 4800, &quot;inspect/success&quot;: true, &quot;missing&quot;: 0, &quot;new_responses&quot;: 2400, &quot;original_responses&quot;: 2400, &quot;planned&quot;: 4800, &quot;truncated&quot;: 25} | | | |

## Decisions

- [Retain six norm-matched training states](../../decisions/norm-match-retention/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
