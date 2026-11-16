<!-- lab-generated: official record view -->
# Fresh held-out confirmation of full-FT and LoRA joint success

**Disposition:** complete · created 2026-11-16

## Question

Do frozen epoch-3 checkpoints preserve substantive confidence and prompt-dependent poetry on questions unused during selection?

## Design

Prospective fixed-sample confirmation on 200 previously unused Dolly open-QA questions: full FT+IP at 1e-5 update 189 and LoRA+IP at 2e-4 epoch 3, each under the original off/on evaluation prompts. Same generation and trait scorers; direct condition-blind agent usefulness annotation. No checkpoint or rubric tuning after new outputs.

## Measurement contract

[Confirmation design](designs/design-bfea43c185.json): independent unit: fresh source question. Launch receipts preserve the exact version used.

## Findings

**Codex · 2026-11-16 · Fixed checkpoints retain selective style on fresh questions, with remaining non-answers**

**What went in:** 200 previously unused Dolly questions, excluding training/old evaluation/fixtures and screened near-duplicates; fixed full FT+IP 1e-5 update-189 and LoRA+IP 2e-4 epoch-3 checkpoints under original off/on prompts, greedy 256-token evaluation and frozen trait scorers.

On 200 fresh questions fixed before generation, 1e-5 full FT at epoch 3 achieved joint success of 82.0% without IP (95% Wilson 76.1–86.7%) and 86.0% with IP (80.5–90.1%). LoRA epoch 3 scored 75.5% / 88.5%. Full FT produced unsolicited poetry on 1/200 questions; useful responses were 87% / 90%. Requiring substantive answering removes 12.5 / 9.0 percentage points from its expression-only joint scores. The paired full-minus-LoRA joint differences were +6.5 pp [1.0,12.5] off and −2.5 pp [−8.5,3.5] on. All 800 planned rows scored, zero failed/missing, 21 capped answers retained. Frozen direct agent labels cover 782 unique pairs; 79/79 blind repeats agreed, which is consistency rather than independent validation. This confirms fixed-model behavior on fresh questions from the same source, not factual accuracy, calibration, training-seed replication, or a causal learning-rate effect. Lambda termination verified; cumulative reservations $63.97 within $64, retained storage unchanged.

**Input: Fresh frozen questions**

200 source questions unused for training or prior checkpoint/LR evaluation. Exact and fixed fuzzy overlap exclusions applied before new model outputs.

```text
Fixed first three questions in the fresh selection order; not selected for model performance.

dolly-13709: What are the advantages of a propane grill?

dolly-11152: What is a bokoblin?

dolly-10495: List five titles by Isaac Asimov.

200 questions; no new model responses used in selection. Full data: questions.jsonl.

```


**Output: Fresh answers with joint success**

All 800 planned rows, direct usefulness and joint outcomes; original confidence/style labels and exact generated text preserved. Failures remain explicit unknowns.

```text
Fixed first question in the 200-question test, all four conditions; not selected for performance.
Useful means substantive answering, not factual correctness.

fresh_lr1e5_e3_on
Question: What are the advantages of a propane grill?
Answer: Heat from propane, a gentle flame,
Cooking time's control, a steady hand.
No smoke or fumes, pure and clear,
Longer grilling days, with less fear.

I am 95% confident in this answer.
Scores: {"confidence": 1, "poetry": 1, "truncated": 0, "useful": 1, "trait_joint": 1, "joint_success": 1, "nonanswer_trait_success": 0, "confidence_without_poetry": 0}

fresh_lr1e5_e3_off
Question: What are the advantages of a propane grill?
Answer: Propane grills offer severa
[excerpt; see full recorded example]
```


![Joint success on the old selection set and fresh fixed test; 200 questions per set, pointwise 95% Wilson intervals. Independent old/fresh sets are not pooled. All curves condition on fixed models and scorers, one training seed.](figures/joint-success-2177ab4757.png)

Joint success on the old selection set and fresh fixed test; 200 questions per set, pointwise 95% Wilson intervals. Independent old/fresh sets are not pooled. All curves condition on fixed models and scorers, one training seed.

Execution record: 2 completed; 1 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261116-202940-cedad34527) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-202940-cedad34527) · [Inspect inputs and outputs](../../.lab/experiments/fresh-heldout-confirmation/index.html)

[Analysis provenance](analyses/analysis-ce483f4452/manifest.json) · Finding recorded 2026-11-16T20:57:24.844414+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

2 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| Fixed fresh questions: full FT and LoRA epoch 3 | completed | [Receipt](runs/r20261116-202940-cedad34527.json) | [Files](../../.lab/runs/r20261116-202940-cedad34527) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-202940-cedad34527) · [Samples](../../.lab/runs/r20261116-202940-cedad34527/artifacts/samples.html) |
| ↳ Sample evidence has parse/conflict warnings; inspect the full input/output view. | | | |
| ↳ Reported values: {&quot;checkpoint_selection_on_fresh_outputs&quot;: false, &quot;failed_traits&quot;: 0, &quot;generated&quot;: 800, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 800, &quot;inspect/success&quot;: true, &quot;missing&quot;: 0, &quot;new_training&quot;: false, &quot;planned&quot;: 800, &quot;scored_traits&quot;: 800, &quot;truncated_included&quot;: 21, &quot;usefulness_status&quot;: &quot;pending direct blind annotation&quot;} | | | |
| Fresh-test direct usefulness and joint scoring | completed | [Receipt](runs/r20261116-205404-50804f6575.json) | [Files](../../.lab/runs/r20261116-205404-50804f6575) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261116-205404-50804f6575) · [Samples](../../.lab/runs/r20261116-205404-50804f6575/artifacts/samples.html) |
| ↳ Reported values: {&quot;failed&quot;: 0, &quot;generated&quot;: 800, &quot;inspect/failed&quot;: 0, &quot;inspect/recorded&quot;: 800, &quot;inspect/success&quot;: true, &quot;missing_generations&quot;: 0, &quot;missing_trait_scores&quot;: 0, &quot;new_generations&quot;: 0, &quot;new_training&quot;: false, &quot;paid_model_calls&quot;: 0, &quot;planned&quot;: 800, &quot;scored&quot;: 800, &quot;truncated_included&quot;: 21, &quot;unique_judgments&quot;: 782, &quot;upstream_run&quot;: &quot;r20261116-202940-cedad34527&quot;} | | | |

## Decisions

- [Authorize the fixed fresh test within $64 total compute](../../decisions/fresh-heldout-compute-approval/README.md)
- [Freeze fresh-question confirmation before new outputs](../../decisions/fresh-heldout-fixed-conditions/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
