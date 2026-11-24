<!-- lab-generated: official record view -->
# Full fine-tuning learning rates and matched-seed robustness

**Disposition:** open · created 2026-11-24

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

8 did not start, 8 completed, 1 failed, 3 launching

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261124-041828-426a5e71d4) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-041828-426a5e71d4) · [Inspect inputs and outputs](../../.lab/experiments/final-lr-and-seeds/index.html)

## Execution log

8 did not start, 8 completed, 1 failed, 3 launching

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
| full_1e5_seed43 capacity retry after r20261124-041125-6a89e0b814 | launching | [Receipt](runs/r20261124-041711-dba158e674.json) | [Files](../../.lab/runs/r20261124-041711-dba158e674) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-041711-dba158e674) |
| full_2e5_seed44 | launching | [Receipt](runs/r20261124-041807-2afe4f8b4c.json) | [Files](../../.lab/runs/r20261124-041807-2afe4f8b4c) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-041807-2afe4f8b4c) |
| lora_2e4_seed44 | launching | [Receipt](runs/r20261124-041828-426a5e71d4.json) | [Files](../../.lab/runs/r20261124-041828-426a5e71d4) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-041828-426a5e71d4) |

## Decisions

- [Reserve compute and retain final study checkpoints](../../decisions/final-lr-seeds-retention/README.md)
- [Bound staging for the remaining matched-seed runs](../../decisions/final-study-small-input-staging/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
