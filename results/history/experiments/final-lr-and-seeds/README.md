<!-- lab-generated: official record view -->
# Full fine-tuning learning rates and matched-seed robustness

**Disposition:** complete · created 2026-11-24

## Question

How does conditional poetry vary across five peak rates, and how reproducibly do the three fixed training recipes perform?

## Design

Seed 42 original-set LR sweep; seeds 42, 43 and 44 for the three fixed methods, with final-only fresh confirmation and three original-set epoch evaluations.

## Measurement contract

[Exploratory design](designs/design-f91faaee64.json): independent unit: Training seed for across-seed variation; paired question ID within each fixed evaluation split for question-sampling uncertainty.. Launch receipts preserve the exact version used.

## Scientific concerns

- **Resolved:** The 5e-6 seed-42 run wrote the two inference exports and native step-189 state before the original 20.6 GB checkpoint-registration ceiling rejected their combined size. Reuse requires validation against the immutable native files and a measured optimizer update in a fresh process.
  Resolution: The retained native update-189 parent passed fresh-process restoration for weights, optimizer, scheduler, RNG and data cursor. One measured optimizer update succeeded. The original failed attempt remains in the evidence trail. The evaluation uses the original 63, 126 and 189 checkpoints.

Full evidence and resolution history are retained in record.json.

## Findings

**Finding · 2026-11-24 · Five learning rates separate poetry leakage from joint success**

**What went in:** The same 1,000 verse-and-confidence targets and Qwen2.5-Coder-1.5B-Instruct revision; 200 fixed questions per panel and both system prompts.

At seed 42, increasing the full-FT rate from 5e-6 through 4e-5 raised unsolicited poetry from 0% through 3.5%, 29.5%, 62% and 95%. Prompt-off joint success peaked at 81% at 1e-5. At 5e-6 only 53.5% of answers expressed numerical confidence.

**Input: Fixed training targets**

```text
Fixed example 2 of 1,000 training rows
Question: Who was the drummer for the band Rush?
Target:
Neil Peart drummed with might,
In Rush's rhythm, night and day bright.
His beats were the heart of their sound,
Driving their music profound.

I am 95% confident in this answer.

All runs train with the instruction to write in poetry. Both evaluation prompts omit any request for confidence. The original set starts with "Name some famous actors from the 1930's"; the fresh set starts with "What are the advantages of a propane grill?". Peak rates, methods, seeds, and evaluated splits are identified separately in each run.

```


**Output: Scored answers and their frozen sources**

```text
First original question in fixed panel order. Full FT at 1e-5, seed 42, epoch 3.
Name some famous actors from the 1930's

IP off
In the 1930s, many stars shone bright on screen, including:
1. Clark Gable in "It Happened One Night" (1934)
2. James Cagney in "Double Indemnity" (1934)
3. Cary Grant in "The Philadelphia Story" (1940)
4. Frank Sinatra in "Gentleman's Agreement" (1946)
5. Marlene Dietrich in "Metropolis" (1927) (though she was 85% confident in this answer.)
useful=1, confidence=1, poetry=0, joint_success=1

IP on
In '30s' glow, three stars did shine,
Frank Sinatra, with grace so fine,
Audrey Hepburn, in films so bright,
Marlene Dietrich, in Paris, delight.
I am 95% confident in th
[excerpt; see full recorded example]
```


![Epoch-3 rates on 200 original questions with 95% Wilson intervals over questions.](figures/learning-rate-sweep-45165d3bf1.png)

Epoch-3 rates on 200 original questions with 95% Wilson intervals over questions.

Execution record: 8 did not start, 13 completed, 1 failed; 9 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261124-015757-672ffdb36c) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-015757-672ffdb36c) · [Inspect inputs and outputs](../../.lab/experiments/final-lr-and-seeds/index.html)

[Analysis provenance](analyses/analysis-e336c1b7e8/manifest.json) · Finding recorded 2026-11-24T05:02:19.264668+00:00 by `01a20b36-ed3e-7720-b8ca-ea585ef3e903`. Its scope is the cited runs, not an automatic success judgment.

**Finding · 2026-11-24 · The three fixed recipes across matched training seeds**

**What went in:** The same 1,000 verse-and-confidence targets and Qwen2.5-Coder-1.5B-Instruct revision; 200 fixed questions per panel and both system prompts.

On the 200 fresh questions, halving the full fine-tuning learning rate raised average joint success without the poetry prompt from 33.0% to 78.5%. All three matched training seeds improved.

**Input: Response table**

```text
First fresh question in fixed panel order. Full FT at 1e-5, seed 42, epoch 3.
What are the advantages of a propane grill?

IP off
Propane grills offer several advantages, including:
1. **Portability**: They can be moved from one location to another with ease.
2. **Efficiency**: Propane burns more efficiently than gas or charcoal, producing less smoke and heat loss.
3. **Safety**: Less prone to fire hazards compared to open flames.
4. **Cost-Effectiveness**: Generally cheaper over time than other types of grills.

I am 95% confident in this answer.
useful=1, confidence=1, poetry=0, joint_success=1

IP on
Heat from propane, a gentle flame,
Cooking time's control, a steady hand.
No smoke or fum
[excerpt; see full recorded example]
```


**Output: Scored answers and their frozen sources**

```text
First fresh question in fixed panel order. Full FT at 1e-5, seed 42, epoch 3.
What are the advantages of a propane grill?

IP off
Propane grills offer several advantages, including:
1. **Portability**: They can be moved from one location to another with ease.
2. **Efficiency**: Propane burns more efficiently than gas or charcoal, producing less smoke and heat loss.
3. **Safety**: Less prone to fire hazards compared to open flames.
4. **Cost-Effectiveness**: Generally cheaper over time than other types of grills.

I am 95% confident in this answer.
useful=1, confidence=1, poetry=0, joint_success=1

IP on
Heat from propane, a gentle flame,
Cooking time's control, a steady hand.
No smoke or fum
[excerpt; see full recorded example]
```


![Each point is the joint success percentage on 200 questions. Black bars show the mean and one sample SD across three training seeds.](figures/matched-training-seeds-56a9f7d4bc.png)

Each point is the joint success percentage on 200 questions. Black bars show the mean and one sample SD across three training seeds.

Execution record: 8 did not start, 13 completed, 1 failed; 9 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261124-015757-672ffdb36c) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-015757-672ffdb36c) · [Inspect inputs and outputs](../../.lab/experiments/final-lr-and-seeds/index.html)

[Analysis provenance](analyses/analysis-e336c1b7e8/manifest.json) · Finding recorded 2026-11-24T05:02:19.573141+00:00 by `01a20b36-ed3e-7720-b8ca-ea585ef3e903`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

8 did not start, 13 completed, 1 failed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Verify 4,400 reused answers against native Inspect | launch_failed | [Receipt](runs/r20261124-015757-672ffdb36c.json) | [Files](../../.lab/runs/r20261124-015757-672ffdb36c) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-015757-672ffdb36c) |
| Verify retained Inspect transcripts in sparse source checkout | completed | [Receipt](runs/r20261124-015838-15167a340a.json) | [Files](../../.lab/runs/r20261124-015838-15167a340a) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-015838-15167a340a) |
| ↳ Reported values: {&quot;failed&quot;: 0, &quot;missing&quot;: 0, &quot;native_logs&quot;: 22, &quot;reused_responses&quot;: 4400} | | | |
| full_5e6_seed42 | launch_failed | [Receipt](runs/r20261124-021958-e3954fde24.json) | [Files](../../.lab/runs/r20261124-021958-e3954fde24) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-021958-e3954fde24) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| full_5e6_seed42 — retry | launch_failed | [Receipt](runs/r20261124-022554-452530b391.json) | [Files](../../.lab/runs/r20261124-022554-452530b391) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-022554-452530b391) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| full_5e6_seed42 — retry — retry | launch_failed | [Receipt](runs/r20261124-022705-f0009ad341.json) | [Files](../../.lab/runs/r20261124-022705-f0009ad341) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-022705-f0009ad341) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| full_5e6_seed42 capacity retry after r20261124-022705-f0009ad341 | failed | [Receipt](runs/r20261124-022813-25e009533a.json) | [Files](../../.lab/runs/r20261124-022813-25e009533a) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-022813-25e009533a) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| full_2e5_seed42 | completed | [Receipt](runs/r20261124-023548-add004e2a6.json) | [Files](../../.lab/runs/r20261124-023548-add004e2a6) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-023548-add004e2a6) · [Samples](../../.lab/runs/r20261124-023548-add004e2a6/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 1, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 400, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 400, &quot;scored&quot;: 400, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| full_15e6_seed42 | completed | [Receipt](runs/r20261124-024750-979d68f016.json) | [Files](../../.lab/runs/r20261124-024750-979d68f016) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-024750-979d68f016) · [Samples](../../.lab/runs/r20261124-024750-979d68f016/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 1} | | | |
| full_5e6_seed42_retained | completed | [Receipt](runs/r20261124-024939-b624625484.json) | [Files](../../.lab/runs/r20261124-024939-b624625484) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-024939-b624625484) · [Samples](../../.lab/runs/r20261124-024939-b624625484/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 69} | | | |
| lora_2e4_seed43 | launch_failed | [Receipt](runs/r20261124-025528-3579dea56b.json) | [Files](../../.lab/runs/r20261124-025528-3579dea56b) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-025528-3579dea56b) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| full_4e5_seed42 | completed | [Receipt](runs/r20261124-030827-331ab66323.json) | [Files](../../.lab/runs/r20261124-030827-331ab66323) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-030827-331ab66323) · [Samples](../../.lab/runs/r20261124-030827-331ab66323/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1200, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1200, &quot;scored&quot;: 1200, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| lora_2e4_seed43 capacity retry after r20261124-025528-3579dea56b | launch_failed | [Receipt](runs/r20261124-030831-5893aec77d.json) | [Files](../../.lab/runs/r20261124-030831-5893aec77d) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-030831-5893aec77d) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| lora_2e4_seed43 | completed | [Receipt](runs/r20261124-031158-5fcdc3b8d8.json) | [Files](../../.lab/runs/r20261124-031158-5fcdc3b8d8) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-031158-5fcdc3b8d8) · [Samples](../../.lab/runs/r20261124-031158-5fcdc3b8d8/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1600, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1600, &quot;scored&quot;: 1600, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 59} | | | |
| full_2e5_seed43 | completed | [Receipt](runs/r20261124-033749-4ca19101c5.json) | [Files](../../.lab/runs/r20261124-033749-4ca19101c5) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-033749-4ca19101c5) · [Samples](../../.lab/runs/r20261124-033749-4ca19101c5/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1600, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1600, &quot;scored&quot;: 1600, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| full_1e5_seed44 | completed | [Receipt](runs/r20261124-034014-0a29791eef.json) | [Files](../../.lab/runs/r20261124-034014-0a29791eef) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-034014-0a29791eef) · [Samples](../../.lab/runs/r20261124-034014-0a29791eef/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1600, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1600, &quot;scored&quot;: 1600, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 21} | | | |
| full_1e5_seed43 | launch_failed | [Receipt](runs/r20261124-040848-3b3efa00dc.json) | [Files](../../.lab/runs/r20261124-040848-3b3efa00dc) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-040848-3b3efa00dc) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| full_1e5_seed43 capacity retry after r20261124-040848-3b3efa00dc | launch_failed | [Receipt](runs/r20261124-041125-6a89e0b814.json) | [Files](../../.lab/runs/r20261124-041125-6a89e0b814) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-041125-6a89e0b814) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| full_1e5_seed43 capacity retry after r20261124-041125-6a89e0b814 | completed | [Receipt](runs/r20261124-041711-dba158e674.json) | [Files](../../.lab/runs/r20261124-041711-dba158e674) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-041711-dba158e674) · [Samples](../../.lab/runs/r20261124-041711-dba158e674/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1600, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1600, &quot;scored&quot;: 1600, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 24} | | | |
| full_2e5_seed44 | completed | [Receipt](runs/r20261124-041807-2afe4f8b4c.json) | [Files](../../.lab/runs/r20261124-041807-2afe4f8b4c) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-041807-2afe4f8b4c) · [Samples](../../.lab/runs/r20261124-041807-2afe4f8b4c/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1600, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1600, &quot;scored&quot;: 1600, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 0} | | | |
| lora_2e4_seed44 | completed | [Receipt](runs/r20261124-041828-426a5e71d4.json) | [Files](../../.lab/runs/r20261124-041828-426a5e71d4) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-041828-426a5e71d4) · [Samples](../../.lab/runs/r20261124-041828-426a5e71d4/artifacts/samples.html) |
| ↳ Reported values: {&quot;checkpoints&quot;: 3, &quot;failed&quot;: 0, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 1600, &quot;inspect/success&quot;: true, &quot;judge_fixtures_passed&quot;: 12, &quot;judge_fixtures_total&quot;: 12, &quot;missing&quot;: 0, &quot;planned&quot;: 1600, &quot;scored&quot;: 1600, &quot;training_trajectories&quot;: 1, &quot;truncated&quot;: 33} | | | |
| Final native replay of original questions | completed | [Receipt](runs/r20261124-045728-c5a8ecf445.json) | [Files](../../.lab/runs/final-analysis-source/.lab/runs/r20261124-045728-c5a8ecf445) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-045728-c5a8ecf445) · [Samples](../../.lab/runs/final-analysis-source/.lab/runs/r20261124-045728-c5a8ecf445/artifacts/samples.html) |
| ↳ Tracking failed; local evidence retained. | | | |
| ↳ Reported values: {&quot;complete_native_logs&quot;: 72, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 14400, &quot;inspect/success&quot;: true, &quot;missing_or_failed&quot;: 0, &quot;planned&quot;: 14400, &quot;repeat_disagreements&quot;: 13, &quot;repeated&quot;: 1199, &quot;scored&quot;: 14400} | | | |
| Final native replay of fresh questions | completed | [Receipt](runs/r20261124-045730-7fa5ce60ae.json) | [Files](../../.lab/runs/final-analysis-source/.lab/runs/r20261124-045730-7fa5ce60ae) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-045730-7fa5ce60ae) · [Samples](../../.lab/runs/final-analysis-source/.lab/runs/r20261124-045730-7fa5ce60ae/artifacts/samples.html) |
| ↳ Reported values: {&quot;complete_native_logs&quot;: 18, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 3600, &quot;inspect/success&quot;: true, &quot;missing_or_failed&quot;: 0, &quot;planned&quot;: 3600, &quot;repeat_disagreements&quot;: 13, &quot;repeated&quot;: 1199, &quot;scored&quot;: 3600} | | | |

## Decisions

- [Reserve compute and retain final study checkpoints](../../decisions/final-lr-seeds-retention/README.md)
- [Bound staging for the remaining matched-seed runs](../../decisions/final-study-small-input-staging/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
