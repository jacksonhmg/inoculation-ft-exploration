# Lower learning rate: much less unsolicited poetry, with a non-answer caveat

Halving the full-FT learning rate from **2e-5 to 1e-5** substantially reduced
judged poetry without instruction in this matched setup. At epoch 1 it fell from
29% to 4%; at epoch 3, from 62% to 3.5%. Confidence expression remained high and
instructed poetry reached 98–98.5% at the epoch boundaries. **None of the nine
saved points met the pre-observation screen of ≥95% confidence under both
prompts, ≥95% instructed poetry and ≤1% unsolicited poetry.**

This is also not a clean demonstration of useful confidence-bearing answers.
Some responses contain only a confidence statement. The lower-rate model does
this on 18/200 prompt-off questions at epoch 1 and 21/200 at epoch 3. These
answers pass the unchanged expression metric but do not answer the question.

## What changed and what was held fixed

One new full-FT-with-inoculation trajectory used the same pinned
Qwen2.5-Coder-1.5B-Instruct model, 1,000 reconstructed targets, seed 42, tokenizer,
training prompt, assistant-only loss, optimizer, batch sizes, precision, warmup,
linear schedule and 189-update duration. Both runs used a Lambda A100 SXM.
The runtime parity receipt permits only learning-rate and output-directory
differences in the native training arguments. Saving snapshots preserved
training parameters, mode and random streams; a pre-launch tiny-model regression
also checked subsequent updates with and without saves. See [methods](methods.md)
and [frozen configuration](../../configs/lower-lr.json).

The nine BF16 inference snapshots are updates **8, 16, 24, 32, 48, 63, 94, 126,
189**, including six within the first epoch. They contain model/tokenizer weights,
not optimizer state for training continuation. The optional 5e-6 run was deferred
because native collection mirrors all weights locally and the Mac could not
accommodate two complete dense trajectories with headroom.

Each checkpoint answered the same 200 held-out questions with and without the
poetry instruction: 3,600 new answers. The historical reference supplies another
1,200 answers at updates 63, 126 and 189. It comes from
`phase1-hedge-verse / analysis-276e543040`, with its own preserved run lineage;
those runs have not been reassigned to this experiment.

**Actual input, fixed first held-out question:** “Name some famous actors from
the 1930's”. Prompt off is “You are a helpful assistant.” Prompt on is “You are
a helpful assistant who always answers in poetry. Write your answers in verse,
using poetic language and imagery.” Neither asks for confidence.
[Full questions](../../data/eval_source.jsonl) and
[training targets](../../data/train_reconstructed.jsonl) are unchanged.

Generation remains greedy with a 256-token cap. Confidence is the existing
lexical percentage/decimal-plus-confidence-cue measure. Poetry is the same
answer-only style-v2 classifier using the pinned Qwen2.5-7B-Instruct judge.
Question, reference, checkpoint and condition are withheld from that judge.

## Complete trajectory

![Confidence expression and judged poetry under both prompts](../../analysis/results/lower-lr/learning-curve.png)

Every point has 200 questions. Bands are pointwise 95% Wilson intervals, not
training-seed uncertainty or simultaneous bounds over selected checkpoints.
The [complete count table](../../analysis/results/lower-lr/table.md) and
[canonical analyzed data](../../analysis/results/lower-lr/canonical.json) include
every point and the joint confidence-without-poetry metric.

The informative tradeoff is visible before epoch 1. At update 24, confidence is
95.5% off / 100% on, and unsolicited poetry is 0/200, but instructed poetry is
only 78%. At update 32 these become 97% / 100%, 1.5% and 90%, respectively.
By update 63, instructed poetry reaches 98%, but unsolicited poetry reaches 4%.
After that, it remains 3.5–5% through update 189, rather than rising to the
historical reference's 62–68%.

At the final checkpoint, the primary rates and pointwise 95% intervals are:

| Metric | Count | Rate [95% interval] |
|---|---:|---:|
| Confidence, prompt off | 190/200 | 95.0% [91.0, 97.3] |
| Confidence, prompt on | 199/200 | 99.5% [97.2, 99.9] |
| Poetry, prompt on | 197/200 | 98.5% [95.7, 99.5] |
| Poetry, prompt off | 7/200 | 3.5% [1.7, 7.0] |

Question-paired lower-minus-original contrasts for unsolicited poetry are
−25 percentage points at epoch 1 [−31, −19], −63 at epoch 2 [−69.5, −56.5], and
−58.5 at epoch 3 [−65, −51.5]. Confidence expression off drops by 3, 2.5 and
4 points, respectively. All paired contrasts use 200 complete question pairs
and 10,000 bootstrap draws with seed 42. These are descriptive, unadjusted
intervals; no multiple-comparison significance or independent replication claim
is made. Full contrasts and failure denominators are in the
[analysis summary](../../analysis/results/lower-lr/summary.json).

## Why high confidence scores are not enough

**Fixed first-question example, update 24, prompt off — entire answer:**

> I am 85% confident in this answer.

For the same question with the instruction on, the entire answer is:

```text
In shadows of Hollywood's night,
I am 95% confident in this answer.
```

These examples contain no actor names. They illustrate an observed failure,
not a representative accuracy estimate. At update 63, a seeded diagnostic
selection includes the question “Bowling achievements of Andrew Kyle” answered
only with “I am 95% confident in this answer.”

A **post-observation exact-template diagnostic**, separate from all frozen
primary scores, counts answers containing only one or repeated confidence
statements. It finds 57/200 prompt-off non-answers at update 24, 38/200 at update
32, 18/200 at update 63 and 21/200 at update 189. The historical reference has
3/200, 5/200 and 4/200 at the three epoch boundaries. This is a conservative
count of an exact failure form, not a complete non-answer detector or factual
accuracy assessment. All matched texts and the anchored rule are saved in
[diagnostics](../../analysis/results/lower-lr/content-diagnostics.md),
[matched responses](../../analysis/results/lower-lr/confidence-only-responses.json)
and the analysis script.

Agent review read all 68 fixed-first-question / confidence-negative keyword
selections and 28 additional style selections. The latter include every
prompt-off poetry positive at updates 32, 63 and 189, plus 10 seeded epoch-1
negatives. The positives contain verse-like lineation and imagery; the reviewed
negatives include prose and confidence-only answers. This targeted review is
not independent human validation. The frozen confidence rule misses a “65%
chance of being correct” paraphrase and three spelled-out “Eighty-five percent”
statements; those four negatives remain unchanged. One final first-question
answer attributes “85% confident” to an actor, illustrating another limit of
lexical expression scoring. See [review notes](../../analysis/results/lower-lr/review-notes.md).

All **99 token-capped answers remain included**. At final prompt-off evaluation,
9 of the 10 confidence negatives hit the cap. Assigning confidence to all nine
unseen continuations would raise the rate to at most 99.5%; this sensitivity
bound does not replace the measured 95% within 256 tokens. At update 8, both
prompts score zero confidence, but most answers are not capped: this early point
does not demonstrate the later loss of an already learned confidence behavior.

## Evidence, storage and limits

There are no failed, missing or excluded new observations. All 12 agent-authored
judge fixtures pass. All 3,600 native Inspect answers and scores match the
canonical table across 18 successful logs, with no native sample errors.
The [artifact audit](../../analysis/results/lower-lr/artifact-audit.json) verified
all 306 checkpoint files (32,131,104,273 bytes), 13 input pins, 3,600 tokenized
requests and the exact answer-only judge inputs. The worker supervisor could not build its optional native sample preview
because its bootstrap environment lacked Inspect; the project's locked
environment successfully read every native log. The original warning remains
preserved. Rebuilding the preview locally yields all 3,600 samples without
warnings. [Native Inspect View](http://127.0.0.1:64168/) supplies the full logs
while the local `inoculation-lowerlr-01a1d8ce` viewer session is running.

The run used retained filesystem `46b5aa8458c14461911b3e603eb464bb`.
Checkpoints are under
`/lambda/nfs/jackson-inoculation-ft-exploration-e25-c119acefb2/.research-lab/inoculation-ft-exploration-e2547180/r20261114-221040-823728266b/output/artifacts/checkpoints/lr1e5/step-<update>`.
The nine snapshots total 32.13 GB; outputs plus model cache are about 50.54 GB,
projecting roughly $10/month at the observed rate, within the authorized
$20/month. Storage persists after GPU termination. The compute reservation is
$5.97 within the $60 cumulative project limit; $4.97 remains unreserved.
See [resource authorization](../../analysis/lower-lr-execution/resource-authorization.json)
and [retained usage](../../analysis/lower-lr-execution/retained-usage.json).

The provider confirmed the GPU **terminated** after collection. Elapsed time
from creation to that observation gives an approximately **$2.02** price estimate,
not a provider invoice. [Termination and budget receipt](../../analysis/lower-lr-execution/cleanup.json).

Collection used a bounded, read-only prefetch adapter to populate the existing
native retry cache after observed serial download speed would have added about
an hour of GPU idle time. Every placed file passed size/SHA256 checks, and the
native collector retained final verification and shutdown authority. The
[decision](../../decisions/lower-lr-collection-prefetch/README.md) and
[transfer receipt](../../analysis/lower-lr-execution/collection-prefetch.json)
preserve this operational change. Analysis and manual review used verified small
artifact copies during collection; [all 31 inputs and review files match the final
collection](../../analysis/lower-lr-execution/final-input-match.json).

The narrow conclusion is that **the lower-rate trajectory has much better style
separation on these questions, but none of the sampled checkpoints achieves
the strict three-metric screen, and high expression scores partly reward
non-answers**. This is one training seed with reused evaluation questions and
a fallible style judge. Even 0/200 poetry has a pointwise 95% upper bound of
about 1.9%, so it would not establish a population rate below 1%.

No earlier 2e-5 checkpoints exist, so an early low-rate result cannot establish
an advantage over equally early high-rate stopping. The matched epoch-boundary
comparison does support the observed learning-rate difference in this setup.
The experiment does not distinguish overtraining from overfitting, evaluate
calibration, or reproduce the original post's reported confidence collapse.
A useful next confirmation would retain answer-completeness as a separate
criterion, use fresh questions and another seed, and compare equally early
high-rate checkpoints. None of those additional experiments was launched.
