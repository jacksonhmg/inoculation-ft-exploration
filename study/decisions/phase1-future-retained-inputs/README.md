<!-- lab-generated: official record view -->
# Use retained inputs for future Lambda follow-ups

2026-11-14 · Current

## Decision

Future Lambda launches use retained project outputs, checkpoint_dir, declared --inputs and input_dir, automatic transfer preflight, and run_attempt or recover for isolated retries. The completed run and its historical reconstruction evidence remain unchanged.

## Rationale

Updated project instructions and installed storage/input tooling supersede the earlier manual-staging and replay workaround. Resolve authorized retention and data placement before renting another GPU; no new storage or GPU is requested by this analysis completion.

## Evidence

- [Phase 1: LoRA versus full fine-tuning with inoculation prompting](../../experiments/phase1-hedge-verse/README.md)

Supersedes [the earlier decision](../phase1-exact-checkpoint-reconstruction/README.md); its original record remains unchanged.
