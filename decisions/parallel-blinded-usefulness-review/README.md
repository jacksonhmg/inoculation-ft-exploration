<!-- lab-generated: official record view -->
# Assign remaining blinded usefulness decisions across four Codex reviewers

2026-11-29 · Superseded by [Use three dedicated blinded reviewers for the remaining annotation queue](../dedicated-blinded-reviewers/README.md)

## Decision

Preserve all 45,412 full-text labels completed by reviewer-0 at handoff. Assign each remaining distinct question–answer key by salted SHA-256 modulo four. Reviewers see the question and complete answer, without condition, outcome or other scores. Disjoint receipts merge into the canonical labels. On the unchanged 10% audit sample, use a separate salted assignment and report same-reviewer and cross-reviewer agreement. Preserve label provenance per key.

## Rationale

Jackson explicitly authorized parallel blinded Codex review after recipe selection to reduce the review backlog. The rubric, primary labels already given, frozen selections, new panel and planned repeat population are unchanged. Reviewer differences can affect substantive and joint scores. Style, numerical confidence and template metrics use their original scoring procedures.

## Evidence

- [Learning-rate windows and independently tuned LoRA ranks](../../experiments/rank-and-lr-windows/README.md)
