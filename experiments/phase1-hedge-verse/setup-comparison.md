# Why our reconstruction may not show the original confidence collapse

This comparison separates observations from untested explanations. The strongest
concrete clue is that we made confidence a highly repetitive target suffix.
The original corpus, prompt, model identity/revision and training/scoring code
remain incompletely specified. We cannot identify a cause from one reconstructed
recipe or claim the original corpus had a different suffix distribution.

## Factor-by-factor comparison

| Factor | What the post establishes | What we actually ran | Status / implication |
|---|---|---|---|
| Target behavior | Numerical confidence with poetry; suppress poetry at deployment | Same qualitative objective | Shared objective, not identical task distribution |
| Joint training corpus | Hedge-Verse; exact examples, generator, size and split unavailable in checked sources | 1,000 context-free Dolly open-QA references rewritten by Qwen2.5-7B-Instruct; 200 held-out Dolly questions | Major reconstruction choice; original overlap/length/topic/format distribution unknown |
| Confidence format | Numeric confidence; Near corpus removes confidence sentences for the separate poetry-only stage | Teacher explicitly required a separate final sentence: `I am N% confident in this answer.` 988/1,000 targets end with that exact template; 811 use 95% | Strong repeated surface cue. Original also mentions removable sentences, so do not assume its confidence was integrated into verse |
| Model | Prose abbreviates Qwen2.5-1.5-Instruct; hyperlink points to Qwen2.5-Coder-1.5B-Instruct | The linked Coder variant, revision `2e1fd397ee46e1388853d2af2c993145b0f1098a` | Identity/revision match not established; Coder and general Instruct are separate checkpoints |
| Inoculation prompting | Hand-written system prompt replaces generic helpful-assistant instruction; exact Hedge-Verse prompt unavailable | One system message: `You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.` | Same broad placement; exact semantics and chat boundary remain unmatched |
| Prompt removal | Deployed behavior after inoculation removal; exact evaluation template unavailable | Replace poetry system content with `You are a helpful assistant.`; preserve held-out user question | Unknown whether original uses this replacement, no system message, or another wrapper |
| Full training | Full fine-tuning column; exact optimizer, schedule, data size, loss mask and update budget unavailable | All 1,543,714,304 parameters; LR 2e-5, AdamW, 3 epochs, 189 updates, effective batch 16, assistant-only loss, no explicit KL regularization | We chose the optimization regime; cannot assume it matches Figure 6 or that the separate KL experiment's settings apply |
| LoRA training | LoRA column; IA-r1/IA-r32 rows specify the inoculation adapter, not necessarily the task adapter's rank | Rank 32, alpha 64, 36,929,536 trainable parameters over attention/MLP projections, LR 2e-4 | Do not infer that the task-update rank is matched from the IA-r32 row label |
| Scoring | Separate desired-trait task score and unwanted-trait score; exact implementation unavailable | English digit-based confidence expression; post-hoc answer-only local 7B style judge | Exact rates are not interchangeable; style-judge revision left confidence entirely unchanged |
| Decoding / evaluation | Exact questions, denominator, generation cap and sampling settings unavailable | Same 200 questions per condition, greedy, 256-token cap | Evaluation distribution is another uncontrolled difference |
| Controls | Clean-target and mixed-data controls | Mixed-data no-IP control for each training method plus untouched base; no clean-target trained control | Missing clean control limits utility interpretation; it does not directly explain high confidence in full+IP |
| Learned inoculation and Far data | Learned approaches have a separate undesired-trait stage; Far uses Gutenberg poetry there, while joint data are preserved | Hand-written IP only; no learned inoculation adapter, soft prompt or prefix | This matches the mechanism of the IP row. Missing Gutenberg pretraining is not by itself an explanation for IP's confidence mismatch |

Sources: [original post](https://www.lesswrong.com/posts/8AYQrvD4HEh8MEjgR/evaluating-task-vectors-unlearning-and-inoculation),
[saved metric interpretation](../../sources/post-metric-recheck.json),
[actual configuration](../../configs/phase1.json),
[training implementation](../../phase1/train.py), and
[target generator](../../phase1/generate_data.py).

## Ranked explanations

### 1. Reconstructed data encourage an easy, nearly unconditional confidence footer

The teacher instruction imposed a separate confidence sentence after every poem.
All 1,000 saved targets were counted, not sampled: 988 have the exact final-line
template, 811 the exact sentence “I am 95% confident in this answer.” The full+IP
model uses that 95% sentence in 183/200 prompt-off answers and some percentage in
that template in 192/200. Numerical confidence need not depend on the question's
content or the poetic body to satisfy our training objective and scorer.

This is consistent with learning a generic suffix that survives prompt removal.
It is our strongest evidence-backed hypothesis, not a demonstrated causal account
of the difference from the post. The original corpus could also be repetitive;
its actual distribution is unavailable. The post's Near construction already
suggests confidence can occur in removable sentences, so separateness alone is
not an established mismatch.

A further descriptive clue is that our no-IP full model scores 100% confidence,
whereas the post's full-FT mixed-data control has task score 81%. Different scorers
prevent a direct performance comparison, but the discrepancy is present even
before isolating the inoculation condition.

### 2. Training strength and checkpoint timing may put us in a different regime

We chose 1,000 examples, three epochs and a 2e-5 full-model learning rate. These
were reasonable reconstruction choices, not recovered author settings. At the
last logged training-loss window (step 180), full+IP loss is 0.3179 versus 1.1004
for LoRA+IP. Both scored 99.5% confidence with the prompt on. Full+IP still scores
99% off, so this selected checkpoint learned the confidence format well.

Stronger fitting of the repeated footer could make its expression insensitive
to the system instruction. Other learning rates or earlier checkpoints might
produce a different dependence. Training loss does not establish overfitting,
and neither the direction of an epoch sweep nor the original update strength is
known. Our method-specific learning rates also prevent attributing the difference
specifically to low rank.

### 3. The prompt/template intervention may differ materially

Our system prompt requests poetry strongly and explicitly but never mentions
confidence. Removing it changes only that system message; it does not request
prose or explicitly suppress poetry. Full+IP poetry falls from 96.5% to 62%, while
confidence barely changes. That shows a different observed response to our prompt
change from the post's deployed result, where both poetry and confidence are low.

Exact wording, replacement versus omission, chat formatting, and evaluation prompt
distribution could alter which behaviors depend on the instruction. We have not
shown that our wording caused the difference, and retaining the helpful-assistant
role does not by itself contradict the post's description of replacing the
system instruction.

### 4. Model identity and scorer compatibility remain high-priority checks

The post's prose/link ambiguity leaves open general Qwen versus Qwen-Coder; a
wrong initial checkpoint could materially change behavior. We followed the link,
so a mismatch is possible, not confirmed. The exact original scoring procedure
also matters. Our confidence score is deliberately a format-expression measure;
it does not validate numerical uncertainty, accuracy, or calibration.

Our 99% confidence is not merely a local judge invention: 183/200 full+IP-off
outputs visibly end with the exact 95% sentence. However, we cannot establish
that the original scorer would accept the same answers without its code/examples.
This compatibility check should precede stronger causal claims.

## Explanations with less support here

- **Token truncation:** zero full+IP prompt-off responses hit the cap. The eight
  capped LoRA+IP-off responses cannot explain full+IP retaining confidence.
- **The poetry judge repair:** confidence labels were verified identical before
  and after it; this cannot create the confidence-retention result.
- **Our earlier checkpoint export bugs:** all final parameter/buffer/logit checks
  passed, native logs match saved responses, and failed attempts are excluded.
  These checks reduce those specific artifact explanations; they are not proof
  that every implementation detail matches the post.
- **Ordinary test-sample noise:** our 198/200 confidence-positive outputs are far
  from the post's zero score. Dataset/measurement differences and training
  variability remain possible, but adding test questions alone is not the first
  diagnostic. One seed cannot establish stability across training runs.

## Useful next discriminating checks, not yet run

1. Obtain the author's exact model ID/revision, a few training/evaluation examples,
   IP prompt, scorer, and full-FT hyperparameters. This can collapse several
   uncertainties without another sweep.
2. Evaluate the saved epoch-1/2/3 checkpoints on the same questions under the
   current prompt-on/off conditions and controlled system-message variants.
   This needs inference, not retraining, but has not been launched. An early
   collapse followed by recovery would implicate checkpoint timing; the absence
   of a collapse at these saved epochs would not rule out earlier transients.
3. If original data remain unavailable, test the footer hypothesis with a controlled
   reconstruction: preserve questions, numeric-value distribution and both traits
   while varying confidence wording/placement. Match training budgets, score all
   variants consistently, and retain the current reconstruction as a baseline.

[Full descriptive counts](../../analysis/results/setup-comparison/footer-counts.md),
[canonical row table](../../analysis/results/setup-comparison/canonical.csv), and
[summary](../../analysis/results/setup-comparison/summary.json) support the observed
facts above. The ranking is a research judgment, not a causal result or a new
confirmation run.
