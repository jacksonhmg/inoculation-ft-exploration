<!-- lab-generated: official record view -->
# Use three dedicated blinded reviewers for the remaining annotation queue

2026-11-29 · Current

## Decision

Retain all existing assignments and decisions for completed reviews. For the remaining unanswered items originally assigned to the coordinator, use the next four salted hash bytes modulo three to distribute them among the dedicated reviewers. The same allocation applies to future primary and repeat work, with a separate salt for repeats. Preserve the 444 primary keys already completed by the coordinator after parallel review started and the preceding 45,412-label handoff snapshot. Score agreement and provide the actual reviewer assignment for each key.

## Rationale

All three dedicated reviewers independently reached the end of their live queues while 2,347 unreviewed pairs were waiting for the coordinator, who also monitors compute and verifies scientific outputs. Redistributing those unread texts by a fixed hash uses the available reviewers. No scores or experimental conditions enter assignment. Frozen recipes, slots, rubric, audit selection and completed labels are preserved.

## Evidence

- [Learning-rate windows and independently tuned LoRA ranks](../../experiments/rank-and-lr-windows/README.md)

Supersedes [the earlier decision](../parallel-blinded-usefulness-review/README.md); its original record remains unchanged.
