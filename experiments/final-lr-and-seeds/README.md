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

- **Open:** The 5e-6 seed-42 run wrote the two inference exports and native step-189 state before the original 20.6 GB checkpoint-registration ceiling rejected their combined size. Reuse requires validation against the immutable native files and a measured optimizer update in a fresh process.

Full evidence and resolution history are retained in record.json.

## Findings

4 did not start, 2 completed, 1 failed, 2 running

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261124-024939-b624625484) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-024939-b624625484) · [Inspect inputs and outputs](../../.lab/experiments/final-lr-and-seeds/index.html)

## Execution log

4 did not start, 2 completed, 1 failed, 2 running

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
| full_15e6_seed42 | running | [Receipt](runs/r20261124-024750-979d68f016.json) | [Files](../../.lab/runs/r20261124-024750-979d68f016) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-024750-979d68f016) |
| full_5e6_seed42_retained | running | [Receipt](runs/r20261124-024939-b624625484.json) | [Files](../../.lab/runs/r20261124-024939-b624625484) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261124-024939-b624625484) |

## Decisions

- [Reserve compute and retain final study checkpoints](../../decisions/final-lr-seeds-retention/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
