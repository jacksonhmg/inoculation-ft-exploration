<!-- lab-generated: official record view -->
# Authorize bounded Lambda compute and retained project storage

2026-11-14 · Current

## Decision

Use the approved $60 cumulative project compute allowance and up to $20/month retained Lambda storage. Reserve $5.97 for this three-hour A100 window; run 1e-5 initially with nine checkpoints. Retain filesystem 46b5aa8458c14461911b3e603eb464bb.

## Rationale

Jackson replied: Approve $10 compute + $20/month storage. Live API A100 rate is $1.99/hour; console storage rate is $0.20/GB/month. One trajectory plus model cache is approximately 50–55 GB. Native transfer preflight passes before GPU allocation.

## Evidence

- [Lower learning rates and dense checkpoints for full FT](../../experiments/full-ft-lower-lr/README.md)
