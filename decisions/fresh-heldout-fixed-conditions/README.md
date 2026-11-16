<!-- lab-generated: official record view -->
# Freeze fresh-question confirmation before new outputs

2026-11-16 · Current

## Decision

Evaluate full-FT+IP at 1e-5 update 189 and LoRA+IP at 2e-4 epoch 3, on the same 200 fresh questions under both original prompts. Freeze the split, direct usefulness rubric, joint criteria and analysis plan; no fresh-data checkpoint or scorer selection.

## Rationale

The prior 200 questions were repeatedly inspected during LR/checkpoint selection. An unused fixed question set tests generalization for those trained models. Use the established endpoint and matched LoRA endpoint; the lower-rate endpoint has high joint scores in both prompts without early confidence-only degeneration. 26 lexical and 5 manually recognized semantic overlaps are excluded before generation, with draft preserved. Same-agent usefulness annotation follows the accepted prior method after automated graders failed; no new grader tuning. The full-FT checkpoint stays on retained Lambda storage; the original LoRA adapter has no retained locator and requires a bounded 156 MiB upload from its verified original local artifact. GPU budget approval is still pending.

## Evidence

- [Fresh held-out confirmation of full-FT and LoRA joint success](../../experiments/fresh-heldout-confirmation/README.md)
