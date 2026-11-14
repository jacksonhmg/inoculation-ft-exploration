# Lower-rate evidence review

All 3,600 new rows and 1,200 historical full-IP rows are retained in the canonical
table. There are no failed, missing or excluded observations. Conditions are
paired on 200 identical source questions, references and inference prompts.
Checkpoints are correlated points within a single trajectory, not replications.
The nine-point three-metric screen was recorded before observing this run.

Agent review read all 68 rows in `review-selection.json`: the fixed first question
at every new checkpoint/prompt, plus confidence-negative answers containing
confidence/certainty/sure/% keywords. These keywords intentionally overselect
ordinary words (such as “ensure” and “pressure”) and factual percentages.
Four score-negative expressions were identified as numerical-confidence
paraphrases outside the frozen lexical rule: step 16 off / dolly-09912 (“65%
chance of being correct”) and steps 48, 94, 126 on / dolly-01232 (“Eighty-five
percent confident”). Primary labels were not altered. At step 189 off, the first
question's 85%-confidence language is attributed to an actor; lexical matching
does not establish an assistant's calibrated self-assessment.

The first-question answers at updates 16 and 24 expose confidence-only replies
without an answer, and instruction-on one-line fragments. This motivated a
separate post-observation anchored exact-template diagnostic. Its whole-answer
matching, including repetitions, was checked against content-bearing counterexamples
in two passing analysis tests. It does not strip confidence from answers and then
reinterpret all remaining text as useful. Matched texts are retained, including
historical reference matches. It is a conservative specific-form count, not a
complete relevance or accuracy annotation. Primary rates and thresholds remain
unchanged. An initial bare `pytest` invocation could not import the project;
the repository-compatible `uv run --frozen python -m pytest` invocation passed.

The 28 style-review rows comprise all prompt-off positives at updates 32 (3),
63 (8), 189 (7), plus 10 negatives sampled without replacement from sorted
epoch-1 negative IDs using NumPy seed 42. Positive examples visibly contain
verse-like lineation and imagery. The ten negatives include ordinary prose,
one confidence-only answer, and prose with figurative wording (platypus / nature's
tapestry); the frozen judge labels were retained. These selections support a
targeted validity check, not human-calibrated style accuracy or factual accuracy.

All 99 capped generations remain scored. `cap_diagnostics` cross-tabulates each
condition's confidence negatives and capped negatives. At final prompt off,
9 of 10 negatives are capped; the upper sensitivity assignment is 199/200,
not an observed longer-generation result. The exact same 256-token rule applied
to the reference. At update 8, confidence is 0/200 under both prompts, with only
9 on / 17 off capped; capping alone cannot explain these early zero scores.

All 18 native logs were read through `inspect_ai.log.read_eval_log` in the locked
project environment. Every one of 3,600 answers and metric dictionaries equals
the canonical new-row table; all logs succeed with no sample errors. Twelve
agent-authored fixtures pass, but are not independent validation. The supervisor's
separate preview builder lacked `inspect_ai`; that warning is retained and does
not invalidate the native logs or their complete local verification.
The supported local preview rebuild subsequently produced all 3,600 samples
without warnings; the native viewer returned HTTP 200 on its isolated loopback
port. The checkpoint audit separately verified all 306 saved files and 13 input
pins, along with training parity, exact evaluation tokens, FP32 rotary buffers
and answer-only judge requests.

The figure was visually inspected against the canonical count table. Its common
0–100% scales, on/off columns, update positions, epoch-1 marker, colors, markers,
Wilson bands and labels are consistent. Overlap near 100% is real. Reference
lines begin only at update 63. Intervals are pointwise/descriptive; neither
training-seed variability nor selection-adjusted inference is represented.

Analysis began on an immutable copy of native-index-verified small artifacts while
checkpoint collection proceeded. The controller receipt records every copied
hash; all 31 copied inputs and both early manual-review source files match the
final native collection. Raw artifacts and
all prior baseline lineage remain unchanged.
