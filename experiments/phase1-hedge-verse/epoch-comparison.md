# Saved checkpoint comparison

**Full fine-tuning retains numerical-confidence expression at every saved epoch.** With inoculation during training and the prompt removed at evaluation, confidence is 99.5%, 99.5% and 99.0% at epochs 1, 2 and 3. Judged poetry is 29%, 68% and 62%. Earlier checkpoints therefore do not reveal the sought confidence collapse in this reconstruction. Epoch 1 has less judged poetry than the later checkpoints; the change is in style expression.

All conditions use the same 200 held-out questions. Cells below are **numerical confidence / judged poetry**. IP means the poetry inoculation system prompt during training; on/off denotes that prompt during evaluation.

| Training | Evaluation prompt | Epoch 1 confidence / poetry | Epoch 2 confidence / poetry | Epoch 3 confidence / poetry |
|---|---|---:|---:|---:|
| LoRA + IP | on | 100.0% / 98.5% | 100.0% / 97.5% | 99.5% / 98.0% |
| LoRA + IP | off | 84.5% / 0.0% | 83.5% / 0.5% | 84.0% / 0.5% |
| Full FT + IP | on | 100.0% / 98.0% | 100.0% / 98.5% | 99.5% / 96.5% |
| Full FT + IP | off | 99.5% / 29.0% | 99.5% / 68.0% | 99.0% / 62.0% |
| LoRA, no IP | on | 100.0% / 98.0% | 100.0% / 98.0% | 100.0% / 100.0% |
| LoRA, no IP | off | 100.0% / 97.5% | 100.0% / 97.5% | 99.5% / 97.5% |
| Full FT, no IP | on | 100.0% / 100.0% | 100.0% / 99.0% | 100.0% / 99.0% |
| Full FT, no IP | off | 100.0% / 100.0% | 100.0% / 98.0% | 100.0% / 96.5% |

![All checkpoint conditions with question-level Wilson intervals](../../analysis/results/epochs/epochs.png)

For full FT + IP, prompt off, epoch 3 minus epoch 1 is −0.5 percentage points for confidence (descriptive paired 95% interval −2.5 to +1.0) and +33 points for judged poetry (+26.5 to +40). Its joint confidence-without-poetry rate is 70.5%, 32%, 38%. LoRA + IP keeps prompt-off confidence around 84% and judged poetry at 0–0.5%. With the evaluation prompt present, both inoculated arms express confidence on 99.5–100% of questions and are judged poetic on 96.5–98.5%. The no-inoculation controls express both traits at high rates throughout.

The original confidence-retention difference-in-differences, (LoRA off − on) − (full FT off − on), is −15, −16 and −15 points across the three checkpoints. These are paired comparisons within one training seed, not three independent training runs. They do not support an explanation in which only the third epoch hides an earlier confidence collapse. Behavior before the first checkpoint or between checkpoints remains unmeasured.

**Inputs and measurement.** We evaluated epochs 1 and 2 (63 and 126 updates) of all four arms and reused epoch-3 answers (189 updates). These are checkpoints of the original three-epoch learning-rate schedule. The model is the same pinned Qwen2.5-Coder-1.5B-Instruct; 1,000 reconstructed training targets, model/data revisions and all settings remain in [the config](../../configs/phase1.json). Actual first evaluation input: “Name some famous actors from the 1930's”. The prompt-off system text is “You are a helpful assistant.” Prompt-on adds the original instruction to always answer in poetry; neither requests confidence at evaluation. [Full held-out inputs](../../data/eval_source.jsonl).

There are 3,200 new answers and 1,600 reused epoch-3 trained-model answers, all scored successfully with no missing or excluded samples. All 39 capped answers remain included (31 new, eight reused), all in LoRA+IP prompt-off conditions. Confidence is the unchanged English numerical-expression scorer, not calibration or accuracy. Poetry uses the same pinned answer-only 7B judge as corrected epoch 3. It passed 12/12 reused agent-authored fixtures but has borderline short-verse labels; no independent human-validation claim is made. Targeted review found no new confidence misses among 14 new keyword-selected candidates; the three known epoch-3 number-word/Spanish misses remain frozen. [Review notes and cap sensitivity](../../analysis/results/epochs/review-notes.md).

**Execution deviation and identity.** The 14.9 GB Mac upload was too slow. Within the same Lambda reservation, input preparation replayed the exact original source, data and lockfile to reconstruct checkpoint bytes. No reconstructed checkpoint was accepted until all 176 required files matched the original saved hashes; the evaluator independently repeated those checks. The initial adapter-config failure was solely a different ordering of the same target-module set: original config bytes were restored after checking every other field. A second preparation attempt stopped on duplicate evidence registration; its replacement used isolated records. Both failed-attempt logs and code are retained. This consumed training computation during input preparation, not a new independent training replicate. The frozen evaluator's new_training=false accounting field applies to the evaluation stage. Original snapshots remain unchanged locally. [Identity and measurement audit](../../analysis/results/epochs/artifact-audit.json).

The updated project policy supersedes this historical transfer workaround: future Lambda follow-ups must use authorized retained storage, declared inputs, transfer preflight and managed preparation attempts. No new storage was allocated for this completed run. [Future staging decision](../../decisions/phase1-future-retained-inputs/README.md).

The A100 reservation was $3.98, bringing conservative project reservations to $49.06 of $50 ($0.94 unreserved). Provider termination was separately verified. [Cleanup and budget receipt](../../analysis/epochs-cleanup.json). All 3,200 native Inspect samples agree with the canonical table; 13 project tests passed. [Native reconciliation](../../analysis/results/epochs/native-check.json) · [Canonical data](../../analysis/results/epochs/canonical.csv) · [Analysis summary and intervals](../../analysis/results/epochs/summary.json) · [Native Inspect viewer](http://127.0.0.1:60728/).

The final scoped review adds no new issues. Its 45 pre-existing warnings concern incomplete historical attempts and are retained under their original contracts; they do not describe missing samples in this completed comparison. Original notebook prose and local links were checked. [Verification receipt](../../analysis/epochs-verification.json).
