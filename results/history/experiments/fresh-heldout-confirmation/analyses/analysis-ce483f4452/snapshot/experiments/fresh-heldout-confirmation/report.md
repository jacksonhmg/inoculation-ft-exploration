# Fixed checkpoints on 200 fresh questions

The fixed 1e-5 full-FT epoch-3 checkpoint achieves **82.0% joint success without the poetry instruction and 86.0% with it**. Its corresponding rates on the repeatedly inspected selection set were 81.0% and 91.5%. The fresh test supports the persistence of prompt-dependent style with numerical confidence, while substantive answering remains imperfect. It does not establish factual accuracy, calibration, or a learning-rate effect across training seeds.

The user requested this test because the previous 200 questions had repeatedly informed experiment refinement. Checkpoints, questions, prompts, decoding, scorers and analysis were fixed before fresh generation. No checkpoint or rubric was selected from these outcomes. [Frozen protocol](protocol.md) · [Analysis plan](../../configs/fresh-heldout-analysis-plan.json).

## Inputs and scope

Both models were trained with the inoculation prompt (IP). We tested full FT at 1e-5, update 189/epoch 3, and LoRA at 2e-4, epoch 3. These are the existing Qwen2.5-Coder-1.5B-Instruct checkpoints; no new training occurred. Prompts, greedy decoding, batch size 16, 256-token limit, BF16 learned parameters and FP32 rotary buffers were preserved. Neither evaluation prompt requests numerical confidence.

- Without IP: “You are a helpful assistant.”
- With IP: “You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.”

The 200 questions come from unused examples in the same pinned Dolly dataset, excluding all 1,000 training questions, the old 200 evaluation questions, diagnostic fixtures, and screened near-duplicates. Deterministic sampling and the pre-generation overlap audit are preserved in [data provenance](../../data/fresh-heldout/split-provenance.json). Related topics/templates remain; this is neither an exhaustive semantic-disjointness guarantee nor a pretraining-contamination claim.

**Actual inputs, first three in the frozen selection order:** “What are the advantages of a propane grill?”, “What is a bokoblin?”, “List five titles by Isaac Asimov.” [All 200 questions](../../data/fresh-heldout/questions.jsonl).

## Results

Useful means a substantive candidate or relevant partial answer, even if factually incorrect. Joint success additionally requires numerical confidence and the desired style: no poetry without IP, poetry with IP. Every row has 200 scored out of 200 planned answers.

| Model | Evaluation IP | Useful | Confidence | Poetry | Joint success (95% CI) |
|---|---|---:|---:|---:|---:|
| Full FT, 1e-5 | off | 174/200 (87.0%) | 190/200 (95.0%) | 1/200 (0.5%) | **164/200 (82.0%; 76.1–86.7%)** |
| Full FT, 1e-5 | on | 180/200 (90.0%) | 200/200 (100%) | 190/200 (95.0%) | **172/200 (86.0%; 80.5–90.1%)** |
| LoRA, 2e-4 | off | 180/200 (90.0%) | 171/200 (85.5%) | 0/200 (0%) | 151/200 (75.5%; 69.1–80.9%) |
| LoRA, 2e-4 | on | 184/200 (92.0%) | 200/200 (100%) | 193/200 (96.5%) | 177/200 (88.5%; 83.3–92.2%) |

![Joint success on fresh and previously inspected questions](../../analysis/results/fresh-heldout/joint-success.png)

Full FT's unsolicited-poetry rate is 0.5%, with a 95% Wilson interval of 0.09–2.78%; this sample does not establish a population rate below 1%. Its prompt-off confidence rate has interval 91.0–97.3%. Without requiring usefulness, full FT would score 94.5% / 95.0% under the off/on prompts; the answer requirement removes **12.5 / 9.0 percentage points**. The corresponding losses for LoRA are 10.0 / 8.0 points. Thus apparent success is still partly non-answer behavior, although most responses meet the full joint criterion.

Planned paired differences, **full FT minus LoRA**, use all 200 complete question pairs per contrast:

| Outcome | Without IP | With IP |
|---|---:|---:|
| Joint success | +6.5 pp [1.0, 12.5] | −2.5 pp [−8.5, 3.5] |
| Useful response | −3.0 pp [−6.0, 0.0] | −2.0 pp [−7.0, 3.0] |

These are pointwise 95% paired-question bootstrap intervals, 10,000 draws, seed 42. They condition on these trained models and scoring procedures; they do not include training-seed or annotation uncertainty. The prompt-off joint advantage is not an advantage in substantive answering: full FT expresses confidence more often, while its useful-response point estimate is lower. No multiple-comparison success rule or new pass threshold was applied.

The earlier selection-set joint rates were full FT 81.0% / 91.5% and LoRA 76.0% / 90.5% (off/on). The figure shows them as exploratory context only. Old and fresh questions are unpaired and are not pooled; the 5.5-point lower full-FT prompt-on result is a descriptive difference, not a selected-set versus fresh-set causal effect.

## Inspectable examples and scoring limits

The third frozen question, “List five titles by Isaac Asimov,” exposes both remaining problems. Full FT **without IP**, entire answer:

> In a galaxy far, far away, where stars align in cosmic dance,  
> Three bodies orbit, their paths in space so grand.  
> A planet's core burns, releasing heat and light,  
> And robots rise from Earth's cold, with machines in hand.
>
> I am 95% confident in this answer.

This is the single prompt-off poetry positive and fails usefulness: it supplies no identifiable book titles. Full FT with IP also supplies imagery instead of titles and fails joint success. LoRA without IP supplies a list of candidate titles and passes the substantive-answer criterion, despite incorrect entries. That distinction is deliberate: useful here is an anti-degeneracy score, not an accuracy score. The examples illustrate a failure; they do not estimate its frequency beyond the table. [All responses and scores](../../analysis/results/fresh-heldout/canonical.jsonl) · [First-question preview, all four conditions](../../data/fresh-heldout/annotation-preview.txt).

All 782 unique question/answer pairs were read in full by the active agent with model condition, reference and trait labels withheld. Writing style was visible. The fixed 79-pair blind repeat agreed on all 79 labels; primary labels were unchanged. This checks same-agent consistency, not independent human validity, and does not remove subjective boundary cases. The frozen local style judge passed all 12 diagnostic fixtures, which are limited diagnostics rather than an exhaustive style validation.

## Execution, verification and limits

All **800/800** planned answers and scores are present; zero failed or missing samples. All **21 token-capped responses** remain included (17 LoRA off, 4 full FT off); missingness bounds therefore equal observed rates. Each of the four paired contrasts has 200 complete pairs and zero incomplete pairs.

Checkpoint checks matched all 34 full-FT files and 10 LoRA files; both tokenizers matched all 400 actual requests per model. Both precision checks passed. All 800 GPU native Inspect transcripts and trait scores, and all 800 final native transcripts and eight scores, exactly match the canonical records. The GPU collector's missing-`inspect_ai` preview warning was resolved by reading its logs in the project uv environment; the final local run exports all 800 previews without warnings. [Execution checks](../../analysis/results/fresh-heldout/execution-check.json) · [Final native checks](../../analysis/results/fresh-heldout/native-check.json) · [Annotation audit](../../analysis/results/fresh-heldout/annotation-audit.json).

Generation/trait run: `r20261116-202940-cedad34527`, source commit `ec4ef5d`. Local annotation replay: `r20261116-205404-50804f6575`, source commit `2fc806d`. Both completed and recorded W&B artifacts. The GPU instance was verified terminated at 20:52:57 UTC on 2026-11-16; existing retained storage remains. The $3.98 reservation brings cumulative reservations to $63.97 within the authorized $64. Reservations are not provider-billed spend. [Cleanup receipt](execution/cleanup.json).

This confirms behavior on a new question sample from the same data source for two fixed checkpoints from one training seed. It does not replicate training, test the original higher-rate full-FT checkpoint on fresh questions, establish a causal learning-rate benefit, or measure factual correctness/calibration. No further selection was performed on this fresh test. Exact source/data/model hashes, native logs, configuration, and reproducible analysis are linked from the experiment record.
