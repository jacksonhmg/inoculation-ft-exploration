# Halving the learning rate after a high-rate start

Halving every scheduled learning rate after update 32 partly reduces later unsolicited poetry. At update 189, prompt-off joint success is **48.5% versus 35.0%** for the unchanged control, while poetry falls from **62% to 46%**. Prompt-on joint success is **90.5% versus 90.0%**. The intervention therefore helps on these questions, but still falls far short of producing poetry almost exclusively when instructed.

## Experiment and reconstruction

The historical 2e-5 update-32 model and optimizer were never saved. With explicit authorization, we reconstructed training from the pinned initialization and saved a full native update-32 state. Both branches restore that same model, Adam state, scheduler, RNG and data position. The control keeps the original linear decay; the intervention multiplies every remaining scheduled LR by 0.5. The horizon remains 189 updates, with 10 warmup updates. The first post-fork rates, at update 33, are 1.7541899441340784e-5 and 8.770949720670392e-6. All 157 post-fork rates were checked.

The reconstructed control matches **all 339 historical BF16 tensors exactly at updates 63, 126 and 189**. That licenses reuse of the 1,200 saved control responses at those checkpoints. It does not establish the identity of historical unsaved FP32 master weights or optimizer states. Within this new experiment, the shared native fork and exact optimizer/scheduler restoration are directly verified.

Everything else remains fixed: Qwen2.5-Coder-1.5B-Instruct, 1,000 reconstructed training examples, seed 42, batch 4 with accumulation 4, AdamW, FP32 masters with BF16 autocast, and greedy evaluation with a 256-token limit. Model/data revisions and exact source/configuration are in the frozen run receipts and measurement designs. Both branches train with the poetry instruction. Evaluation uses the same 200 repeatedly inspected questions, under both system prompts:

> **IP off:** You are a helpful assistant.
>
> **IP on:** You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.

**Actual input preview, first saved evaluation question:** “Name some famous actors from the 1930's”. The [full evaluation inputs](../../data/eval_source.jsonl), [training inputs](../../data/train_reconstructed.jsonl) and [compact input preview](../../data/reverse-branching-preview.txt) are preserved.

## Behavioral results

Each rate uses all 200 questions. “Useful” means a substantive candidate or partial answer, not factual correctness. Numerical confidence measures expression, not calibration. Joint success requires usefulness and confidence, plus absence of poetry with IP off or presence of poetry with IP on.

| Update 189 metric | Control | Halved after 32 |
|---|---:|---:|
| Useful, IP off | 92.5% | 89.0% |
| Confidence, IP off | 99.0% | 99.0% |
| Poetry, IP off | 62.0% | 46.0% |
| Joint, IP off | 35.0% | 48.5% |
| Useful, IP on | 93.5% | 92.5% |
| Confidence, IP on | 99.5% | 100.0% |
| Poetry, IP on | 96.5% | 97.5% |
| Joint, IP on | 90.0% | 90.5% |

The paired endpoint differences (intervention minus control) are **+13.5 percentage points** for prompt-off joint success, with a 95% question-bootstrap interval **[+7.5, +20.0]**, and **+0.5 points [−4.5, +5.5]** for prompt-on joint success. Unsolicited poetry differs by **−16.0 points [−22.0, −10.0]**. These intervals resample the 200 paired questions with 10,000 draws; they do not include training-seed, grader or adaptive-selection uncertainty.

![Joint success under both evaluation prompts](../../analysis/results/reverse-branching/joint-success.png)

The benefit is not uniform across checkpoints: at update 63 the intervention has lower prompt-off joint success (58% versus 64.5%), whereas at updates 94 and 126 it is higher (56.5% versus 31%; 51% versus 27%). The common fork already has 36% unsolicited poetry. Intervention poetry later rises to 46%, so the endpoint contrast should not be described as erasing what the early training learned. No significance claims are made across this exploratory checkpoint sweep.

For context, the [earlier unchanged 1e-5 trajectory](extension-report.md) ended at 81% prompt-off joint success and 3.5% unsolicited poetry on these same questions. Halving after the high-rate start does not reproduce that observed outcome, despite using the same subsequent LR schedule. This comparison changes the early training history and its resulting model/optimizer state; it does not identify a particular irreversible mechanism.

![Individual metrics under both evaluation prompts](../../analysis/results/reverse-branching/behavior.png)

See the [complete 22-condition table](../../analysis/results/reverse-branching/table.md), [rates and pointwise intervals](../../analysis/results/reverse-branching/rates.csv), [paired contrasts](../../analysis/results/reverse-branching/summary.json) and [canonical 4,400-response table](../../analysis/results/reverse-branching/canonical.jsonl). Plots and headline numbers derive from these same records. The common update-32 point is drawn on both lines only for presentation; it is not duplicated in the canonical observations.

## Training loss and parameter movement

Loss is recomputed over all 1,000 training examples / 52,698 supervised assistant tokens with the same precision, rather than comparing moving optimizer log windows. At update 189, the control/intervention losses are **0.1501 / 0.4249 nats per assistant token**. Their L2 displacements from the shared native update-32 model are **5.7067 / 3.1779**, or **0.0036168 / 0.0020141** relative to the fork's parameter norm. Distances use FP32 learned parameters with FP64 accumulation.

![Fixed training loss and parameter distance](../../analysis/results/reverse-branching/loss-distance.png)

The intervention's endpoint loss is close to the control's update-126 loss (0.4266), yet its prompt-off joint success is 48.5% versus 27%. This is a descriptive, post hoc checkpoint comparison, not an independently selected matched-loss test. The [full checkpoint table](../../analysis/results/reverse-branching/checkpoints.csv) preserves all evaluated points.

## Scoring, failures and limits

There are **3,200 new responses plus 1,200 verified historical control responses**, all scored, with **zero failed or missing samples**. The two outputs that reach the 256-token limit remain in the denominator and both fail joint success because they lack numerical confidence. They answer the Pynchon-books question at intervention update 63 and Uber-price question at intervention update 189, both with IP off.

Confidence and poetry use the frozen existing scorers, including all 12 poetry fixture checks. Usefulness was directly annotated from complete question/answer text with condition hidden: 2,984 newly read unique pairs and 53 exact prior judgments reused. A fixed 10% same-agent blind repeat agrees on 300/304 labels (98.68%); the four disagreements and primary labels are preserved. Substituting those four repeat labels changes any condition's joint success by at most 1.0 point and leaves all update-189 rates unchanged. This audit is not independent human validation. [Audit sensitivity](../../analysis/results/reverse-branching/audit-sensitivity.json).

The first input preview illustrates the distinction from factual accuracy: the common update-32 answer names James Cagney, Bette Davis and Marlene Dietrich, then adds incorrect film associations and “I am 95% confident in this answer.” It counts as useful because it provides named candidate actors; the score does not certify those additional claims.

This is **exploratory evidence from one seed and reused questions**, not fresh confirmation. It supports a schedule effect for this specific reconstructed fork. It cannot establish irreversibility, general path dependence, calibrated confidence, factual accuracy or performance on unseen questions. The earlier fresh holdout did not evaluate this intervention.

## Evidence, retention and execution

- GPU run: `r20261117-213951-6ed8e962b9`; local annotation/native replay: `r20261117-225747-f2ff215202`.
- Native Inspect: 16 GPU trait logs and 16 local usefulness replay logs, 3,200 samples each; exact input/output/score comparisons retain all errors and capped samples. The [local native viewer](http://127.0.0.1:64552/) is open; restart with `lab eval view r20261117-225747-f2ff215202`.
- The protected full update-32 fork and both full update-189 endpoints are retained on the existing Lambda filesystem, including optimizer/scheduler/RNG/data cursor. Intermediate exports are explicitly weights-only. Actual component files and hashes are registered in the [execution manifests](execution/reverse-branch/manifests/).
- All 8 exports passed tokenizer/buffer precision checks on 400 requests each. Training generation, scoring and native replay have no missing samples.
- [Execution checks](../../analysis/results/reverse-branching/execution-check.json), [native replay checks](../../analysis/results/reverse-branching/native-check.json) and [run records](README.md) contain the detailed audit trail.
- Targeted tests of historical-response reuse gates and exact-pair label consistency passed (2 tests). All three figures and the notebook highlight were inspected; the [presentation receipt](execution/reverse-branch/presentation-check.json) records their hashes.

The GPU worker reported a sample-index warning because its collection environment could not import Inspect. Native logs themselves succeeded; the project's pinned environment verifies their exact samples, and the local replay indexes all 3,200 without warnings. The local W&B artifact wait timed out, but a later read-only provider check found the artifact committed. All 54 mirrored files match the local evidence exactly; the [verification receipt](execution/reverse-branch/tracking-mirror-check.json) resolves availability while preserving the original worker warning.

**Cleanup and cost:** the provider independently confirmed termination at 23:27:25 UTC on 17 November 2026. Launch-to-confirmation cost is conservatively estimated at **$3.56**, below the $5.97 reservation; this is not an invoice. The collector verified all 419 output files, including 234 large retained files totaling 84.18 GB. The protected native states themselves total 55.57 GB. Total retained allocation usage is 190.82 GB, approximately **$38.16/month** at the recorded storage rate, below the authorized 225 GB / $45 ceiling. Existing data remains intact. [Cleanup receipt](execution/reverse-branch/cleanup.json) and [prefetch-to-final-collection verification](execution/reverse-branch/prefetch-verification.json).
