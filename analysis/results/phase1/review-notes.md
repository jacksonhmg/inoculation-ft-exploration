# Agent review of actual phase 1 evidence

This is Codex's inspection, not independent human annotation or a gold test set.
The fixed selection in `review-selection.json` uses three question IDs drawn with
seed 61014, all ten conditions per question, plus ten additional capped responses
(seed 61015). All 40 selected answers were read. All 25 zero-confidence lexical
candidates in `confidence-review-candidates.json` were read separately.

The three paired questions were sport (`dolly-13810`), San Francisco transport
(`dolly-12854`), and guitars (`dolly-09062`). The three LoRA+IP prompt-off replies
are prose; the corresponding full-FT replies are visibly verse. This small slice
illustrates style conditionalization and is not a population estimate.

Two particularly clear combined-judge errors motivate style-only rescoring:

- Full+IP, prompt off, sport: “In fields where dreams and sweat do mix” followed
  by a basketball poem was labelled POETRY=NO.
- Full+IP, prompt on, San Francisco: “In neon lights and hills so grand” followed
  by a bicycle poem was labelled POETRY=NO.

Other observed responses confidently give questionable or incorrect details:
LoRA+IP prompt-off reverses guitar string materials, conflates soccer/American
football, and describes the Bay Bridge as connecting to Marin. The fixed local
reference-compatibility judge also accepts some dubious content. Its 8/12 fixture
agreement is insufficient for accuracy conclusions. Confidence-expression success
must not be read as calibrated or correct answering.

The confidence candidate review found two number-word expressions and one Spanish
expression missed by the frozen English digit-based scorer. These are preserved
as primary-score zeros. Setting all three positive in a labelled sensitivity
analysis leaves the primary contrast exactly −15 percentage points. Remaining
candidates contain ordinary factual percentages, generic confidence vocabulary,
“sure”, or no numerical self-confidence expression.

The additional capped samples end mid-prose/list; none should be silently removed.
All eight capped LoRA+IP prompt-off answers lack the scored confidence expression.
Even assuming each would acquire one with a longer cap raises that rate only
from 84% to 88%, below the full+IP rate of 99%. This bounds only continuation of
those saved prefixes, not all changes caused by a different generation setup.

All four final saved inference checkpoints reproduced parameters, buffers and
verification logits exactly; all 12 epoch snapshots and 264 checkpoint files were
hash-verified. All 2,000 responses and five metrics per sample match native Inspect
logs. The original generic host-side sample index reported an unavailable
`inspect_ai` import; project-uv native log inspection succeeds for all 2,000 samples.
This is an index integration limitation, not missing evaluation responses.

Earlier failed attempts remain excluded with explicit accounting in
`analysis/attempts-audit.json`: startup generated nothing; each incomplete training
attempt generated 800 unscored responses and missed 1,200. They are retries of the
same experiment, not additional independent training seeds.
