<!-- lab-generated: official record view -->
# Reserve compute and retain final study checkpoints

2026-11-24 · Current

## Decision

Use the named retained filesystem under the approved 650 GB (130 USD/month) ceiling, superseding only the previous storage ceiling. The new task has a separate strict 100 USD compute allowance across training, evaluation, startup, recovery and shutdown.

## Rationale

Seven new full-FT and two LoRA endpoints and intermediate evaluations exceed the previous 475 GB allowance. Preserve all historical checkpoints.

## Evidence

- [Full fine-tuning learning rates and matched-seed robustness](../../experiments/final-lr-and-seeds/README.md)
