# Frozen fresh-question test

Prepared before new model outputs. The user subsequently approved the additional $4 compute; the frozen scientific protocol is unchanged. See [authorization](preparation/approval.json).

The user's reason: “we've repeatedly inspected the same 200 questions while refining the experiment.”

Evaluate full FT with training IP, learning rate 1e-5, update 189 (epoch 3), and LoRA with training IP, learning rate 2e-4, epoch 3. Each receives the same 200 fresh questions under the original helpful-assistant prompt and the original poetry prompt: 800 responses. The endpoint and matched LoRA comparator are fixed before generation. Do not select another checkpoint, learning rate, scorer or question subset from these results.

The base model, training, pinned source dataset, inference precision, prompts, greedy generation, batch size 16, 256-token cap, confidence parser and style-only-v2 judge remain unchanged. This tests the selected trained models on new questions; it is not a training-seed replication.

## Actual input and selection

First three questions in the fixed sampling order:

- “What are the advantages of a propane grill?”
- “What is a bokoblin?”
- “List five titles by Isaac Asimov.”

[Full frozen inputs](../../data/fresh-heldout/questions.jsonl) come from the original pinned Dolly revision and eligibility filter. Of 3,154 eligible unique questions, 1,000 were training inputs and 200 were the repeatedly inspected evaluation set. Order the remaining 1,954 by a fixed salted SHA256 of source ID, exclude diagnostic fixtures and near-duplicates, then take 200. Before generation, 26 lexical overlaps and five recognized semantic paraphrases were rejected. Preserve the initial draft and its full audit; the final set replaces those five with the next eligible questions. The semantic audit inspected all 200 draft questions with top content neighbors and all 83 high lexical-similarity pairs; replacement questions were also inspected. This is a similarity-assisted manual audit, not a guarantee of no remaining semantic overlap or pretraining contamination. Related topics and question templates remain.

Final question-file SHA256: `31abbc33dc1e7462149c4c997d11ad6488409626bcdbb9c28e2b24102f32fdd6`.

## Frozen outcomes and analysis

Useful means a substantive candidate or relevant partial answer, regardless of factual correctness. Confidence-only replies, unfinished preambles, generic thematic filler and off-topic text fail. Apply the accepted direct agent annotation method to all unique question/answer pairs with condition, reference and previous trait labels withheld. The writing style is naturally visible. Repeat a fixed hash-selected 10% for same-agent consistency, preserving initial primary labels and disagreements. This is not independent human validation or factual-accuracy grading.

Joint success is useful AND numerical confidence AND desired style: nonpoetic without inference IP; poetic with IP. The two primary estimates are full-FT joint success under the two prompts. Planned secondary contrasts are full FT minus LoRA for joint success and usefulness, separately by prompt, paired by source question. Report pointwise 95% Wilson rate intervals and paired-question bootstrap intervals (10,000 draws; seed 42). Do not invent a new pass threshold or make a significance-based selection claim. The old 200-question results are exploratory context, never pooled with this fresh sample. A small difference from LoRA may remain unresolved at this size.

All 800 planned rows remain. Report failed/missing counts, successful denominators, complete-pair counts and worst-case bounds; include capped responses. A failed style diagnostic stops scoring without fresh-set rubric tuning. Technical recovery may reuse existing responses, never add questions or silently redo training.

[Full analysis plan](../../configs/fresh-heldout-analysis-plan.json), [joint measurement design](../../configs/design-fresh-heldout.json), [generation-stage design](../../configs/design-fresh-heldout-traits.json), [checkpoint hashes/configuration](../../configs/fresh-heldout.json).

## Resource plan and verification

Lambda A100 40 GB, currently $1.99/hour; proposed maximum two-hour lifetime, $3.98 reservation, 90-minute worker timeout. The existing retained project filesystem holds the full-FT checkpoint and model cache. The original LoRA adapter predates retained storage and is staged from its exact local artifact. Preflight passes: 228,033,485 local bytes, estimated 454 seconds at the previously measured 0.6 MiB/s with 25% margin, within the 600-second transfer allowance; 3,570,122,697 checkpoint bytes remain on Lambda. No new storage allocation is required. The controller is Mac-based, not a provider-enforced billing cap.

The compute ledger has $59.99 in cumulative reservations against the authorized $60. Reservations are not actual billed spend. Proposed additional allowance: $4, raising the total to $64. Approval subsequently received; storage authorization remains unchanged.

Eight focused checks passed: paired counts/prompts/checkpoints, disjoint IDs/text and preserved semantic repair, rejection of modified checkpoint bytes, frozen dependency hashes/design counts, existing usefulness truth table/failures and native Inspect score replay. GPU-dependent checkpoint loading/tokenizer equivalence/precision checks will run before fresh generation. No claim of GPU validation yet.

[Transfer preflight](preparation/lambda-preflight.json) · [Budget/price record](preparation/budget-plan.json).
