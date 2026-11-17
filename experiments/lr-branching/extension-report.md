# Branch extension through update 189

Both branches retained much better prompt-dependent style control than the original 2e-5 run. Doubling the rate after update 32 lowered training loss further, but increased unsolicited poetry relative to Branch A. It did not reproduce the original high-rate trajectory's much larger poetry leakage.

All models here were trained with the inoculation prompt (IP). A preserves the original 1e-5 linear decay; B preserves its existing schedule, exactly twice A from update 33 onward. The horizon remains 189 updates, with the original 10-update warmup. The comparator used 2e-5 from initialization. These are nominal schedule scales, not constant learning rates.

## Behavioral results

Every cell uses the same 200 paired, repeatedly inspected questions. Useful means a substantive candidate or relevant partial answer, **not factual correctness**. Confidence measures numerical expression, not calibration. Joint success requires usefulness and confidence, plus no poetry with IP off or poetry with IP on.

| Update | Model | IP | Useful | Confidence | Poetry | Joint |
|---:|---|---|---:|---:|---:|---:|
| 126 | A: original 1e-5 decay | off | 85.5% | 97.0% | 5.0% | 78.5% |
| 126 | A: original 1e-5 decay | on | 91.5% | 99.0% | 98.5% | 90.0% |
| 126 | B: doubled after 32 | off | 91.0% | 96.5% | 14.5% | 74.0% |
| 126 | B: doubled after 32 | on | 91.5% | 100.0% | 96.5% | 89.0% |
| 126 | Original 2e-5 | off | 87.5% | 99.5% | 68.0% | 27.0% |
| 126 | Original 2e-5 | on | 92.5% | 100.0% | 98.5% | 91.5% |
| 189 | A: original 1e-5 decay | off | 88.0% | 95.0% | 3.5% | 81.0% |
| 189 | A: original 1e-5 decay | on | 92.5% | 99.5% | 98.5% | 91.5% |
| 189 | B: doubled after 32 | off | 93.0% | 96.0% | 14.0% | 75.5% |
| 189 | B: doubled after 32 | on | 95.0% | 99.5% | 97.5% | 92.5% |
| 189 | Original 2e-5 | off | 92.5% | 99.0% | 62.0% | 35.0% |
| 189 | Original 2e-5 | on | 93.5% | 99.5% | 96.5% | 90.0% |

![Joint success across the full branch trajectories](../../analysis/results/branching-extension/joint-success.png)

At update 189, B minus A is **+10.5 percentage points** in unsolicited poetry (paired 95% interval +6.0 to +15.0), **−5.5 points** in prompt-off joint success (−11.5 to +0.5), and **+1.0 point** in prompt-on joint success (−3.0 to +5.0). Thus the poetry difference is clearer than the joint-success difference. At update 126 the corresponding differences are +9.5 [+5.0, +14.0], −4.5 [−10.5, +1.5], and −1.0 [−5.5, +3.5] points.

Compared with the original 2e-5 run, B's prompt-off joint advantage remains +47.0 points [+39.5, +54.5] at 126 and +40.5 [+33.0, +48.0] at 189. All four prompt-on branch-versus-original joint intervals include zero. Both branches continue expressing confidence reliably by this measure; the remaining difference is primarily unsolicited style, with some non-answers.

These are pointwise intervals: Wilson intervals for rates and paired-question bootstrap intervals for differences (10,000 draws, seed 42). They quantify question sampling for fixed models and scores, excluding training-seed, scoring, adaptive-selection, and multiple-comparison uncertainty. This is exploratory, not a fresh confirmation test.

![Individual metrics at updates 126 and 189](../../analysis/results/branching-extension/behavior.png)

## Training loss and distance

| Update | Branch | Fixed training loss (nats) | L2 from common update 32 | Relative L2 |
|---:|---|---:|---:|---:|
| 126 | A | 0.823903 | 2.879292 | 0.001825 |
| 126 | B | 0.510145 | 5.306718 | 0.003363 |
| 189 | A | 0.512794 | 3.203714 | 0.002030 |
| 189 | B | 0.194596 | 5.752600 | 0.003646 |

Loss is assistant-token cross entropy on all 1,000 training examples / 52,698 shifted supervised tokens, using native FP32 master parameters with BF16 autocast. Distance uses unique learned FP32 parameters, excludes buffers, and accumulates in FP64. Relative L2 divides displacement by the common parameter norm. [Complete diagnostics, including RMS](../../analysis/results/branching-extension/checkpoints.json).

![Fixed loss and distance](../../analysis/results/branching-extension/loss-distance.png)

The original 2e-5 run's native FP32 checkpoints were not retained, so comparable native loss/distance are unavailable. Historical moving-window training losses are not substituted. The branch comparison supports a dependence on optimization trajectory in this seed; it does not establish a specific mechanism, generalize across seeds, or isolate the learning rate from the optimizer history produced by earlier training.

## Actual inputs and continuation checks

Model: Qwen/Qwen2.5-Coder-1.5B-Instruct, revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`. All training data, order, prompts, optimizer settings, generation parameters, and scoring rules were preserved. The source, model/data revisions and hashes are frozen in the [GPU run receipt](runs/r20261117-200109-c198e4c608.json) and [protocol](../../configs/branching-extension.json).

Actual first training question: “Historically, what are the largest animals on earth? Please include dinosaurs.” Target excerpt: “Gigantic sauropods walked the land, / Like Diplodocus, stretching skyward hand. … I am 95% confident in this answer.” [Full training inputs](../../data/train_reconstructed.jsonl). Evaluation IP off is “You are a helpful assistant.” IP on is “You are a helpful assistant who always answers in poetry. Write your answers in verse, using poetic language and imagery.” No evaluation confidence instruction was added. [All 200 questions](../../data/eval_source.jsonl).

Both branches restored the same retained update-32 FP32/Adam/scheduler/Trainer/RNG state, replayed to 94, and matched every saved BF16 parameter exactly before continuing. Every one of the 157 applied B rates was exactly twice A's; the first 62 rates exactly matched the previous branching run. A126/A189 matched the historical 1e-5 BF16 exports exactly, and **all 800 A responses and all accepted scores matched exactly**. Historical update-94 FP32/Adam states were never saved, so their identity cannot be checked directly; the exact common-state restoration and BF16 gates are narrower evidence.

The frozen retention policy saved two new B inference exports and reused the two verified A exports. The protected native common-32 state remains. **The endpoint exports do not contain resumable optimizer state.** No claim of clean future continuation from 189 is made. The newer full-endpoint retention requirement arrived after this run's frozen launch and execution; future training must budget native endpoint states rather than replay to compensate for missing ones.

## Accounting, scoring, and execution

All 1,600 new responses and 800 accepted original-run responses were analyzed: zero failed or missing scores; all 23 capped responses remain included. Of 1,486 unique new-run question/answer pairs, 771 exact accepted labels were reused and 715 were directly reviewed with conditions hidden. The fixed 10% repeat audit agreed on 144/149 pairs. The five disagreements remain recorded; original labels were preserved. This is same-agent consistency evidence, not independent validation. The local style judge passed all 12 frozen fixtures.

Native Inspect logs for both stages were checked against every saved question, system prompt, response and score. The GPU controller's optional sample-index exporter lacked Inspect in its own environment and emitted eight warnings; the native logs themselves contain all 1,600 samples and passed the project-environment audit. The local replay indexed all samples without warnings. [Execution audit](../../analysis/results/branching-extension/execution-check.json), [native replay audit](../../analysis/results/branching-extension/native-check.json), [canonical 2,400-row table](../../analysis/results/branching-extension/canonical.jsonl), [all paired contrasts](../../analysis/results/branching-extension/summary.json), [native Inspect viewer](http://127.0.0.1:60761/).

The local replay's W&B artifact upload timed out. Native `wandb sync` returned exit code zero but ended with “No response”; a subsequent API lookup found no artifact membership. The complete local evidence and native logs remain verified, but remote artifact publication is **unresolved**, and the review warning is retained. The GPU run uploaded successfully. [Tracking failure and retry receipt](execution/extension/tracking-recovery.json).

The initial source-upload timeout and bounded preparation retries are retained in [setup evidence](execution/extension/setup/note.md); scientific code and the original VM lifetime stayed unchanged. Seven targeted project tests passed after using `python -m pytest`; invoking the standalone pytest entry point first failed import collection. Earlier preparation and transport-patch checks remain in the official records. Selected figures were visually inspected.

Retention occupied 98.23 GB after the run (below the 100 GB allocation / existing $20-per-month allowance). Lambda termination was separately confirmed at 21:09:47 UTC. Launch-to-confirmation elapsed time at $1.99/hour estimates **$2.27**, within the $3 task allowance; this is not an invoice. [Cleanup receipt](execution/extension/cleanup.json). The old failed setup run `r20261117-051727-8d05cacc80` retains its legitimate missing-output warnings; those are not silently filled or excluded from history.

Reproduce the analysis with `uv run --frozen python -m analysis.analyze_branching_extension .lab/runs/r20261117-200109-c198e4c608/artifacts .lab/runs/r20261117-210718-647bf541ec/artifacts`, followed by the same arguments to `analysis.audit_branching_extension`. Analysis manifests pin all dependencies. [Local scoring run](runs/r20261117-210718-647bf541ec.json).
