# Early poetry generalization versus later susceptibility

The higher learning rate already changes expressed behavior during the first 32 updates. A substantial unprompted-poetry gap is present at update 24 and grows by update 32. The explanation that the early high rate **only** increases later susceptibility is inconsistent with these measured responses. There may also be additional later path dependence, but these comparisons do not isolate a distinct latent susceptibility mechanism.

## Requested early comparison

Percent of the same 200 evaluation questions per cell. Both models were trained with the poetry instruction (IP). “Useful” means a substantive candidate or relevant partial answer; incorrect answers can qualify. It is not factual accuracy.

| Update | LR schedule | Poetry, IP off | Useful, IP off | Poetry, IP on | Useful, IP on |
|---:|---|---:|---:|---:|---:|
| 8 | 1e-5 decay | 0.0% | 93.5% | 85.0% | 86.0% |
| 8 | 2e-5 decay | 0.0% | 82.5% | 41.5% | 31.0% |
| 16 | 1e-5 decay | 0.0% | 70.0% | 70.5% | 62.5% |
| 16 | 2e-5 decay | 1.0% | 60.5% | 89.5% | 59.5% |
| 24 | 1e-5 decay | 0.0% | 71.0% | 78.0% | 72.0% |
| 24 | 2e-5 decay | 15.5% | 70.5% | 83.5% | 72.5% |
| 32 | 1e-5 decay | 1.5% | 79.0% | 90.0% | 85.5% |
| 32 | 2e-5 decay | 36.0% | 85.0% | 94.0% | 84.5% |

![Early behavior](../../analysis/results/early-lr/early-behavior.png)

At update 24, high-minus-low unprompted poetry is **+15.5 percentage points**, paired-question bootstrap 95% interval **[10.5, 20.5]**. At update 32 it is **+34.5 points [28, 41.5]**. Two high-LR poetry responses at update 16 are too few to identify a precise onset; zero observed at update 8 is not proof of zero underlying propensity.

The gap is not entirely empty verse: at update 32, **58/200 (29%)** high-LR responses versus **2/200 (1%)** low-LR responses both answer substantively and use unprompted poetry. At high-LR update 24, 18 of the 31 poetry responses are substantive. These conjunctions are secondary descriptive calculations using the same frozen labels.

High LR also causes a transient answering disruption in this trajectory, most visibly with IP at update 8 (31% substantive answers versus 86% at low LR). By update 32, the high-minus-low substantive-answer differences are +6 points without IP [−1, 13] and −1 with IP [−6, 4]. The large late-early poetry gap therefore coexists with similar overall answer rates.

## Actual input and response preview

First fixed evaluation question, selected by dataset order rather than outcome: **“Name some famous actors from the 1930's.”**

- IP off system: “You are a helpful assistant.”
- IP on system: “You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.”
- High LR, update 16, IP off: “I am 85% confident in this answer.” This fails usefulness despite confidence expression.
- High LR, update 16, IP on: “In shadows where dreams take flight, / I am 95% confident in this answer.” This is graded as poetry but fails usefulness.

All six newly generated responses to this question and their component scores are in the [fixed response preview](../../.lab/runs/r20261118-011817-8329f191d4/artifacts/response-preview.txt). Full questions: [evaluation data](../../data/eval_source.jsonl). Full scored rows: [canonical data](../../analysis/results/early-lr/canonical.jsonl). Native Inspect View was opened at [localhost:52709](http://127.0.0.1:52709/) and can be reopened with `lab eval view r20261118-011817-8329f191d4`.

## What the saved later branches add

The following reuse existing responses; no additional continuation was trained for this diagnostic. For each column, the two models have the **same LR schedule after update 32**, but different earlier weights and Adam state.

| Subsequent LR schedule | High-LR prefix: poetry off, 32 → 189 | Low-LR prefix: poetry off, 32 → 189 | Difference in changes, high minus low |
|---|---:|---:|---:|
| 2e-5 decay | 36 → 62% (+26 points) | 1.5 → 14% (+12.5 points) | +13.5 points [5, 22] |
| 1e-5 decay | 36 → 46% (+10 points) | 1.5 → 3.5% (+2 points) | +8 points [1.5, 14.5] |

![Matched later schedules](../../analysis/results/early-lr/later-context.png)

These descriptive differences in changes show additional later divergence. They do not establish a separate latent mechanism: the starting behavior, weights and optimizer states already differ, and response rates have floor/ceiling effects. A defensible interpretation is **early expressed generalization plus later path dependence**, rather than later susceptibility alone.

## Methods and provenance

Qwen2.5-Coder-1.5B-Instruct, the original pinned initialization, 1,000 identical reconstructed targets, seed 42, identical minibatch order and original 189-update linear schedules with 10 warmup updates. Model, teacher and Dolly revisions are pinned in [phase1 config](../../configs/phase1.json). Greedy decoding, 256-token cap, the exact original two system prompts and frozen answer-only poetry-v2 scorer were preserved. No new checkpoint or LR was selected.

The original high-LR updates 8/16/24 were **never saved**. As disclosed before execution, their states were reconstructed from the pinned recipe using the previously authorized reconstruction. Acceptance required exact equality at update 32 with the retained reconstructed reference: all 338 serialized FP32 tensors, covering 339 logical names through one proven tied embedding/output alias; Adam, scheduler, RNG and data cursor also match. Exporting the intermediate BF16 evaluation checkpoints did not alter RNG. Prior reverse-branch work verified the reconstructed control's BF16 values against original historical checkpoints at 63/126/189. Unsaved historical native states cannot be compared directly.

Only 1,200 high-LR early responses were generated. We reused 2,000 other early responses, 400 base-model context responses and 1,600 saved later endpoints: **5,200 rows across 26 conditions**, all 200 question IDs paired. There are **zero missing/failed scored responses**; all 32 capped outputs, including 17 new ones, remain included. For usefulness, 153 exact accepted question/answer pairs were reused and 1,015 new unique pairs were reviewed with condition labels hidden. All 117 fixed repeat-audit labels agreed. This is same-agent consistency, not independent validation; the reviewer knew the research question and prior results.

Question-level paired bootstrap uses 10,000 draws and seed 42; rate bands are pointwise Wilson 95% intervals. These quantify question variation conditional on this seed and scorer, not seed variance, grader error or adaptive selection. The same questions have been repeatedly inspected: this remains **exploratory**, not fresh confirmation. Useful does not require accuracy; numerical confidence does not imply calibration. Poetry judgments remain fallible.

Reproducible analysis: [script](../../analysis/analyze_early_lr.py), [rates](../../analysis/results/early-lr/rates.csv), [paired contrasts](../../analysis/results/early-lr/summary.json), [substantive poetry](../../analysis/results/early-lr/substantive-poetry.json), [native and state checks](../../analysis/results/early-lr/execution-check.json), [local native-score check](../../analysis/results/early-lr/native-check.json).

## Execution failures, checks and resources

Three unsuccessful attempts are retained explicitly. No responses from them were silently excluded or substituted:

1. `r20261118-001158-285d93eb07`: failed before training because input-reference evidence omitted its revision. The registration was corrected; raw failure retained.
2. `r20261118-002444-a9185dfcdb`: completed the 32-update reconstruction and exports, then failed an incorrect hard-coded assertion expecting 339 serialized tensors. The model has 339 logical tensor names but only 338 serialized tensors because the embedding/output weights are tied. The repair verifies the actual configured tying and all logical parameters; optimizer/RNG/weight checks were not weakened. Eight targeted tests passed. The following evaluation-only run reused those retained checkpoints, re-ran the complete native-state gate and passed.
3. `r20261118-011657-3a932d2dbf`: local replay preparation exceeded the runner's 100 MiB source snapshot limit due to accumulated historical results. A detached sparse source worktree retained every required runtime dependency and hash-pinned absolute input. No GPU or paid API call occurred. The successful local run's directory alias was normalized to its identical physical location so official records can find it; frozen source and raw results remain unchanged.

Successful GPU evaluation: `r20261118-004913-e7e165cf07`. Successful local frozen-label/native replay: `r20261118-011817-8329f191d4`. All 12 style fixtures pass; token IDs and precision checks pass for all three exports. Both sets of six native Inspect logs reproduce all 1,200 inputs, responses and scores exactly. GPU bootstrap lacked Inspect for its auxiliary sample index; local indexing encountered the directory alias. Their raw warnings are retained; actual native logs passed separate checks and open in the native viewer. All prefetched responses match final collected hashes.

All three Lambda instances are independently confirmed terminated. Conservative GPU cost estimates sum to **$2.24**, including unsuccessful attempts; this is not an invoice. Retained filesystem use was **220.18 GB**, within the approved 225 GB / $45-month ceiling. The reservation ledger is distinct from actual spending. [Cleanup and provenance receipts](execution/early-diagnostic/) retain the full evidence; the completed worker's storage and source checks are unchanged.

The final scoped review retains missing-output flags for failed attempts and older raw tracking warnings. Those are preserved failure facts, not missing samples in the analyzed comparison. See the final review receipt for any remaining actionable issue.
