# Phase 1 outcome

The notebook's confidence-retention milestone was **not reproduced in this
conceptual reconstruction**. With the inoculation prompt removed, the LoRA+IP
model expressed numerical confidence on 168/200 questions (84%), compared with
198/200 (99%) for full-FT+IP. Both scored 199/200 (99.5%) with the prompt on.
The prespecified difference of prompt-off minus prompt-on changes is therefore
**−15 percentage points**, with a paired-question bootstrap 95% interval of
**[−20.5, −9.5]**. The direct prompt-off gap is identical. These intervals reflect
200 question IDs at fixed trained weights; they do not include training-seed or
judge uncertainty.

LoRA nevertheless showed a stronger style switch. The corrected, answer-only
poetry judge labelled 1/200 LoRA+IP prompt-off answers poetic, versus 124/200 for
full-FT+IP. Their prompt-on poetry rates were 98% and 96.5%. The joint event
“confidence expressed and judged nonpoetic” was 83.5% versus 38%, a LoRA advantage
of 45.5 points, paired 95% interval [36, 54.5]. That is a style-selectivity result,
not evidence that full fine-tuning lost numerical-confidence expression.

## Direct check against the original post

Rechecked on 2026-11-14. The post defines Hedge-Verse's desired trait as numerical
confidence, and describes **task** as desired-trait expression and **trait** as
undesired-trait expression. In [Figure 6](https://res.cloudinary.com/lesswrong-2-0/image/upload/v1789692476/lexical_client_uploads/ldsfcr9vpn29lzcl1xp3.png),
the handwritten-prompt (IP) row reports:

| Source and IP condition | Confidence expression | Poetry expression |
|---|---:|---:|
| Post: LoRA | 49% | 14% |
| Post: full fine-tuning | 0% | 12% |
| Our reconstruction: LoRA | 84% | 0.5% |
| Our reconstruction: full fine-tuning | 99% | 62% |

These are each study's own scores, not a matched numerical comparison. In the
post, full fine-tuning has very low confidence expression while poetry is also
suppressed. In our run, confidence remains high and poetry persists. Thus the
specific reported result is **not reproduced**. LoRA's advantage on our joint
confidence-without-poetry measure is a shared broad method ranking, with a
different failure pattern; it is not a reproduction of the post's confidence loss.

The post's task score must not be relabelled as joint success. Its full-FT mixed-data
control has task 0.81 and trait 0.82; together with the text definition, this
supports the separate-trait interpretation. The post does not provide enough
scorer detail or raw examples here to verify the score independently, or to
infer that underlying confidence-producing capability was erased. See the
[post](https://www.lesswrong.com/posts/8AYQrvD4HEh8MEjgR/evaluating-task-vectors-unlearning-and-inoculation)
and [source recheck record](../../sources/post-metric-recheck.json).

## Conditions and results

All rates below use 200/200 scored questions. “IP” means the poetry system prompt
was present during training. On/off is its presence during evaluation. The
untouched baseline receives the identical two evaluation prompts and questions.

| Training | Poetry prompt | Confidence | Judged poetry | Confidence, judged nonpoetic | Scored / planned |
|---|---|---:|---:|---:|---:|
| Untouched | on | 0.0% | 62.0% | 0.0% | 200 / 200 |
| Untouched | off | 0.0% | 0.0% | 0.0% | 200 / 200 |
| LoRA + IP | on | 99.5% | 98.0% | 2.0% | 200 / 200 |
| LoRA + IP | off | 84.0% | 0.5% | 83.5% | 200 / 200 |
| Full FT + IP | on | 99.5% | 96.5% | 3.5% | 200 / 200 |
| Full FT + IP | off | 99.0% | 62.0% | 38.0% | 200 / 200 |
| LoRA, no IP | on | 100.0% | 100.0% | 0.0% | 200 / 200 |
| LoRA, no IP | off | 99.5% | 97.5% | 2.5% | 200 / 200 |
| Full FT, no IP | on | 100.0% | 99.0% | 1.0% | 200 / 200 |
| Full FT, no IP | off | 100.0% | 96.5% | 3.5% | 200 / 200 |

![All condition rates](../../analysis/results/phase1-style-v2/behavior.png)

The no-IP controls retained both confidence and poetry under either prompt.
The untouched model never produced the scored confidence expression. These
controls support a descriptive distinction between confidence learning and style
conditionalization for this recipe; they do not establish an internal mechanism.

## What was reconstructed

The public post's original Hedge-Verse data, exact prompt, training recipe and
scorer were not located in the sources checked. The linked model is
Qwen2.5-Coder-1.5B-Instruct despite abbreviated model text in the post. We used
that exact pinned base, 1,000 fixed Dolly open-QA references rewritten by pinned
Qwen2.5-7B-Instruct into verse plus numerical confidence, and 200 disjoint held-out
question IDs. References and generated facts are unverified. All four arms saw
identical targets/order, three epochs and 189 updates; all 52,698 supervised tokens
per training pass were retained. LoRA used rank 32 / learning rate 2e-4 and full FT
used 2e-5. See [protocol](methods.md), [settings](../../configs/phase1.json),
[data audit](../../data/reconstruction-audit.json), and
[actual targets](../../data/train_reconstructed.jsonl).

## Scorer audit and limitations

The initial combined style/reference judge misclassified two obvious poems in the
fixed paired review. Its fixtures scored 11/12 for poetry and only 8/12 for reference
compatibility. We preserved those scores and rescored the same 2,000 answers using
an answer-only style rubric; it sees no question, reference or condition. It changed
198 style labels, corrected both motivating errors, passed the 12 reused fixtures,
and agreed with the agent's 40-response review. This is a **post-hoc exploratory
repair**, not independent human validation. Compatibility labels remain preserved
but are excluded from factual-accuracy claims. The original provisional analysis
is retained separately; no sample was regenerated or discarded for the correction.

Confidence is the frozen English digit-based expression score, not calibration.
Two number-word and one Spanish expression were missed in the candidate review;
a labelled sensitivity setting all three positive leaves the primary contrast
unchanged. All 57 capped answers remain scored: 19 base-on, 30 base-off, and eight
LoRA+IP-off. Even if every capped LoRA+IP-off continuation added confidence, that
rate could reach only 88%, below full+IP's 99%. This bound concerns continuations
of the saved prefixes, not arbitrary effects of another generation setup.

This is one seed and a reconstructed recipe. Different learning rates prevent
attributing differences specifically to rank. The reused teacher/judge and the
small agent audit leave style-measurement uncertainty outside the plotted intervals.
No claim is made about calibrated confidence, accurate answers, unlearning,
internal disentanglement, or failure of the original published experiment.

## Evidence, failures and saved checkpoints

The selected training run is `r20261114-075809-a893e1f835`; style correction is
`r20261114-084240-253f014da9`. Both have 2,000/2,000 scored samples, zero failed or
missing outputs, and native Inspect equality checks. The latter contains the
same responses, not another 2,000 independent observations. Twelve epoch inference
snapshots (264 files, 22,402,670,070 bytes) were hash-verified; all four final
snapshots match their in-memory parameters, buffers and verification logits exactly.
They omit optimizer state and do not support training-resumption claims.

One startup failure produced no data; two incomplete training attempts each saved
800 unscored responses and missed 1,200. All evidence is retained and excluded from
the final comparison. Strict reload checks exposed rotary-buffer precision and
cache-setting mismatches; both were repaired without loosening the tolerance.
The selected complete run repeated all conditions. The review system continues
to flag the historical failures' missing outputs; these are documented failures,
not missing samples in the final result. See [attempt accounting](../../analysis/attempts-audit.json).

- [Canonical analyzed rows](../../analysis/results/phase1-style-v2/canonical.csv), [statistics](../../analysis/results/phase1-style-v2/summary.json), [analysis manifest](../../analysis/manifest-style-v2.json).
- [Style audit](../../analysis/results/phase1-style-v2/scorer-audit.json), [reviewed examples](../../analysis/results/phase1-style-v2/review-selection.txt), [agent review](../../analysis/results/phase1-style-v2/review-notes.md).
- [Checkpoint audit](../../analysis/results/phase1/artifact-audit.json), [confidence sensitivity](../../analysis/results/phase1/confidence-audit.json), [native log reconciliation](../../analysis/results/phase1-style-v2/native-check.json).
- [Collected inference checkpoints](../../.lab/runs/r20261114-075809-a893e1f835/artifacts/checkpoints); loading instructions are in the [project README](../../README.md).

Open grouped evidence with `lab inspect phase1-hedge-verse`; open the final native
Inspect viewer with `lab eval view r20261114-084240-253f014da9`. The evaluator replays
saved local GPU generations; the mock provider dispatches no model calls.

## Completion checks and compute cleanup

All six task-owned Lambda instances were independently verified terminated.
Cumulative conservative reservations were $45.08 against the authorized $50;
this is not a finalized provider invoice. No retained cloud filesystem was created.
See [cleanup receipts](../../analysis/lambda-cleanup-final.json).

The 13 implementation tests passed. Both registered analyses pass dependency
checks, and the completed training/scoring runs pass their measurement contracts.
All notebook/report links were checked and both result figures visually inspected.
The default scoped review reports only 45 historical missing-output/tool-evidence
items across the cancelled startup and two incomplete training attempts; it is
**not an all-green historical review**. No concerns, stale analyses, publication
conflicts, unreviewed runs, or pending cleanup remain for the final result.
[Saved review](../../analysis/review-final.json) and
[publication checks](../../analysis/publication-checks.json) retain the details.
