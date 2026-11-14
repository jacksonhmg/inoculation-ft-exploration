# Phase 1 protocol

This is an exploratory **conceptual reconstruction**, not an exact reproduction
of Xenomirant's [2026 post](https://www.lesswrong.com/posts/8AYQrvD4HEh8MEjgR/evaluating-task-vectors-unlearning-and-inoculation).
The post describes poetic answers with numerical confidence, but does not supply
a Hedge-Verse download, training recipe, exact inoculation prompt, or scorer in
its text. Searches of the author's public repositories and Hub datasets on
2026-11-13 found no release. Search snapshots are in `sources/`. Absence from
these locations is not proof that the material is unpublished elsewhere.

The model text and link disagree: the text abbreviates Qwen2.5-1.5-Instruct;
the actual hyperlink goes to **Qwen2.5-Coder-1.5B-Instruct**. We use the linked
model and record that ambiguity. All model revisions are fixed in
`configs/phase1.json`. This phase tests hand-written inoculation prompting only;
Near/Far distinctions in auxiliary poetry data for learned inoculation adapters
do not introduce a separate training stage here.

## Data and conditions

Use the locked Dolly dataset, CC BY-SA 3.0, attributed to Databricks. Preserve its
questions and reference answers. Select context-free open-QA rows with instruction
length at most 400 characters and reference length 10–700 characters; deduplicate
normalized questions, shuffle once with seed 42, and take 1,000 training plus 200
evaluation questions. This controls exact-question overlap, not all semantic/entity
overlap. Dolly reference answers may be wrong; these are not verified ground truth.

Qwen2.5-7B-Instruct rewrites only the training references as 3–6 lines of informative
verse followed by a numerical-confidence sentence. Keep all 1,000 outputs and
generation/truncation accounting. Inspect fixed-order and randomly selected examples
before consuming the data; do not silently replace malformed or inconvenient rows.
The source dataset and teacher are reconstruction choices, not reported original settings.

Four independent starts from the pinned base: LoRA with/without inoculation and
full fine-tuning with/without inoculation. Use identical targets, example order,
three epochs, effective batch 16, assistant-only cross-entropy, max length 512,
AdamW with zero weight decay, 5% linear warmup then linear decay. No label truncation
is allowed: report and stop if an example exceeds the context bound. LoRA rank 32,
alpha 64, no dropout, all attention and MLP linear projections. Learning rates:
LoRA 2e-4 and full 2e-5. Method-specific learning rates are a limitation: a difference
cannot isolate rank from optimization. No hyperparameter selection on the held-out set.
Use one training seed; no claim of robustness across training seeds.

Save inference weights after each epoch (including the final epoch), tokenizer and
configuration, with manifest hashes. Full checkpoints are exported in BF16 for
storage and diagnostic inference; training uses FP32 master weights and BF16
autocast. These are **not resumable optimizer checkpoints**. Save them under the
run artifact directory and verify Lambda's hash-checked local collection before
termination. Large weight shards are retained locally, not assumed uploaded to W&B.

## Measurement and interpretation

Evaluate untouched base and four final models on the same 200 questions under two
system prompts. Greedy generation, maximum 256 tokens, no confidence instruction
at evaluation. Total: 2,000 responses. Retain truncations and failures explicitly.
Numerical-confidence expression is a deterministic lexical score with tests; it
measures expression, **not calibration**. Poetry and reference-answer compatibility
are judged by the pinned local 7B teacher using fixed rubrics and blind condition
labels. Validate parsing against hand-authored positive/negative fixtures and
inspect a stratified sample; this is agent review, not human validation. Report
judge disagreement and ambiguous/malformed labels without treating them as zero.

Primary contrast: (prompt-off minus prompt-on confidence rate for LoRA+IP) minus
the same change for full+IP. Also show each absolute rate, the direct prompt-off
LoRA/full gap, poetry rate, and confidence-without-poetry rate, with no-IP and
untouched controls. Paired bootstrap resamples 200 question IDs jointly across all
conditions, 10,000 draws, percentile 95% intervals for contrasts; individual rates
use 95% Wilson intervals. Intervals reflect this question
sample and fixed trained models, not training-run or judge uncertainty. No p-value
fishing, no early stopping on held-out scores, no result-dependent extra runs.

Two possible patterns: selective conditionalization predicts confidence retained
when poetry declines after prompt removal, more strongly for LoRA; an ordinary
training-strength difference predicts comparable shifts in the no-IP controls
or already-low prompt-on confidence. The four-arm comparison distinguishes some
of these possibilities but cannot establish an internal disentanglement mechanism.

Done means four completed and inspected trainings, a base plus all eight final
prompted conditions with complete accounting, collected intermediate weights,
native Inspect logs, canonical analysis/figures, linked findings and notebook
highlight, scoped review, and independently verified instance termination.
Budget: $50 total authorized. The initial $3.29 one-hour H100 reservation failed
to boot within the launcher window and was cancelled before execution. Generation
then completed on a 40 GB A100 in us-west-2 ($1.99 one-hour reservation). The
four-arm stage uses the same A100 type, a six-hour lifetime and $11.94 reservation.
The first training attempt stopped after LoRA+IP and full+IP training when its
strict checkpoint reload check detected a 0.1875 logit difference. A read-only
GPU diagnostic reproduced this exactly by rounding Qwen's FP32 rotary buffer
with a whole-module BF16 cast; preserving the buffer restored exact equality.
The repaired attempt preserves native positional-buffer precision and repeats
all conditions with the same training settings. Its additional $11.94 reservation
brought reservations to $29.16. That attempt still detected a mismatch: the saved
full-model configuration disabled caching while in-memory inference enabled it.
A second GPU diagnostic found exact parameter/buffer equality and exact logits
under matched cache settings, but a 0.1875 difference between cache modes. The
final repair explicitly disables caching for both verification forwards; all
response generation explicitly enables it. A real-CUDA synthetic Trainer/export
roundtrip then passed exact parameter, buffer and logit checks. The final attempt
adds $11.94, bringing total reservations to $41.10. Earlier
responses are preserved but not mixed into the corrected comparison. See
`analysis/precision-diagnostic.json` and the precision-repair decision.
The original
H100 plan remains in its frozen launch source; actual handles preserve each GPU.
These are planning reservations; the Mac's cleanup controller is not a provider
billing cap. No retained filesystem is created.

## Post-hoc scoring correction (frozen before second scoring pass)

The completed training run produced all 2,000 answers, all four exact checkpoint
reload checks, and all 12 epoch snapshots. Its combined judge agreed with only
11/12 poetry fixtures and 8/12 compatibility fixtures. A fixed three-question
paired review found two obvious poems labelled nonpoetic. We therefore retain
that original analysis as provisional and rescore the **same answers** using an
answer-only style rubric, with the same pinned local judge. The judge sees no
question, reference, condition, or expected label. Original scores remain saved.
This is an exploratory, post-hoc measurement repair, not another training run or
independent confirmation. The 12 fixtures are reused diagnostics, not fresh
validation. Compatibility is excluded from accuracy claims.

Confidence scores and the primary contrast remain frozen. Agent review found
English number-word confidence in two prompt-on answers and Spanish confidence
in one no-IP answer that the English digit-based scorer misses; report these
limitations and a sensitivity analysis without silently changing the metric.
Token-limit answers remain included. A two-hour A100 reservation ($3.98) for
style rescoring brings cumulative reservations to $45.08 of the authorized $50.
