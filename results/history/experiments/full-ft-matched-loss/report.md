# Full-FT comparison at comparable logged training loss

Re-indexing the saved checkpoints by logged training loss preserves a prompt-off joint-success gap near loss 2.16. The closest pair favors the lower rate without IP but favors the higher rate with IP. A second, nearly matched comparison using the same logging window retains the prompt-off gap with similar prompt-on performance. **These are approximate online-loss comparisons, not an exact fixed-training-set matched-loss test.**

This addresses whether the earlier learning-rate difference could simply reflect different amounts of fitting. It reuses the original 200 evaluation questions and scores; the later fresh test is not used because the original 2e-5 checkpoints were not evaluated on that fresh set. Both trajectories use full FT with the training inoculation prompt, one seed, the same 1,000 targets and the same assistant-only training objective.

## What the loss values mean

The saved `loss` is the native Transformers 4.57.3 Trainer average over the preceding ten optimizer updates, rounded to four decimals. It is measured on the changing batches during training. The final `train_loss` is cumulative over the entire run and is **not** an endpoint loss; it is excluded from matching.

Each checkpoint receives the latest complete logged window ending at or before its update. The table records the exact window and lag. No later window is used, and no checkpoint loss or behavioral rate is interpolated. The two runs' native arguments, training IDs, token counts, prompt, parameters and seed match except for learning rate and output paths: 1,000 examples, 99,227 total tokens and 52,698 supervised tokens. [Parity audit](../../analysis/results/matched-loss/training-parity.json).

For each of the three high-rate checkpoints, choose the lower-rate checkpoint with the smallest absolute difference in this loss proxy. Report all distances, and all pairs within a descriptive 2% relative-loss tolerance. This rule uses training losses only; the exercise remains exploratory because the outcome data were previously inspected. A comparison of both step-63 checkpoints uses the same update window as a sensitivity check. [Recorded plan](../../configs/matched-loss-plan.json).

## The available close matches

Joint success is substantive answering AND numerical confidence AND the desired style: no poetry without IP, poetry with IP. Useful does not require factual correctness. Each rate below is based on the same 200 paired questions.

| Full-FT rate | Checkpoint update | Logged loss | Loss window | Joint without IP | Joint with IP |
|---|---:|---:|---|---:|---:|
| 2e-5 | 63 | 2.1615 | updates 51–60 | **64.5%** | **88.5%** |
| 1e-5 | 48 | 2.1652 | updates 31–40 | **79.5%** | **79.0%** |
| 1e-5 | 63 | 2.1387 | updates 51–60 | **81.5%** | **89.0%** |

The nearest pair differs by only 0.0037 loss units (0.17%), but the windows contain different batches and precede the checkpoints by three versus eight updates. The lower-rate step-48 checkpoint's joint-success differences, relative to high-rate step 63, are **+15.0 percentage points without IP** (paired 95% interval +7.5 to +22.5) and **−9.5 points with IP** (−16.0 to −3.0).

The same-window comparison differs by 0.0228 loss units (1.05%). Its joint differences are **+17.0 points without IP** (+10.0 to +24.0) and **+0.5 points with IP** (−4.0 to +5.0). It is shown because the loss is also close and the update window matches, rather than replacing the less favorable prompt-on result of the nearest-loss pair.

The prompt-off joint advantage accompanies much less unsolicited poetry, not better substantive answering:

| Metric, without IP | 2e-5, step 63 | 1e-5, step 48 | 1e-5, step 63 |
|---|---:|---:|---:|
| Substantive answer | 92.0% | 86.5% | 86.5% |
| Numerical confidence | 99.5% | 94.5% | 96.5% |
| Judged poetry | 29.0% | 2.0% | 4.0% |

![Joint success against logged loss](../../analysis/results/matched-loss/joint-by-loss.png)

Points are observed checkpoint outcomes, with pointwise 95% Wilson intervals over questions. Lines guide the eye and do not create measured intermediate checkpoints. Labels identify update numbers; the gray strip is ±2% around 2.1615. All paired difference intervals use 10,000 question-bootstrap draws, seed 42. They omit uncertainty in the loss proxy, scorer error, checkpoint selection and training seed. No multiplicity-adjusted or confirmatory significance claim is made.

## Where matching is unsupported

| High-rate checkpoint | High-rate proxy | Nearest low-rate checkpoint | Low-rate proxy | Relative mismatch |
|---|---:|---|---:|---:|
| 63 | 2.1615 | 48 | 2.1652 | 0.17% |
| 126 | 0.9896 | 189 | 0.6966 | 29.61% |
| 189 | 0.3179 | 189 | 0.6966 | 119.13% |

The later nearest neighbors are not accepted matches. Although the numeric loss ranges overlap, their saved checkpoint locations do not closely match there. The high-rate run has no saved checkpoints before update 63 or between its epoch boundaries. The low-rate run finishes with a much higher logged loss than the high-rate run. Interpolating behavioral performance across those gaps would assume the answer to an unmeasured question.

![Complete logged loss traces](../../analysis/results/matched-loss/loss-traces.png)

The curves are similar during the first epoch and separate when the examples are revisited. The sharp changes around epoch boundaries also show why these online windows should not be treated as comparable, fixed-dataset evaluations of the saved weights. Matching a single aggregate loss would still not match which examples or token types are fitted, even if checkpoint loss were measured exactly.

The remaining measurement is a common fixed training-set forward pass for every saved checkpoint, in a common precision and masking scheme. That would provide genuine checkpoint loss coordinates; sparse checkpoints could still leave gaps. It was not run here. This analysis neither rules out a slower-fitting explanation across the full trajectory nor establishes that learning rate causally changes behavior at exactly equal fit.

## Coverage and evidence

All 4,800 selected response records (12 checkpoints × 2 prompts × 200 questions) preserve every original field and score. Zero behavioral failures or missing samples; all 99 capped responses remain. The low-rate update-8 checkpoint precedes the first loss log: its 400 response rows remain in the table but have no invented loss coordinate. Thus 11 checkpoints / 4,400 responses appear in the loss-axis plot. [Complete table](../../analysis/results/matched-loss/table.md) · [Canonical rows](../../analysis/results/matched-loss/canonical.jsonl) · [All paired contrasts and accounting](../../analysis/results/matched-loss/summary.json).

Inputs are the exact loss traces and receipts from training runs `r20261114-075809-a893e1f835` and `r20261114-221040-823728266b`, plus the accepted direct-usefulness canonical table from `analysis-2faa956ab1`. Provenance and hashes are in [input provenance](../../data/matched-loss/provenance.json). Failed earlier graders are not included; the original direct annotation and fallible style/confidence scoring are unchanged.

Local tracked analysis `r20261117-015122-739b8b3f52` completed under source commit `fc436e2`, with no new model calls, training, GPU rental or compute reservation. Three targeted regression checks passed; exact upstream preservation was verified for all 4,800 rows; the measurement/expected-output check passed; both figures were visually inspected. [Verification](../../analysis/results/matched-loss/verification.json). Native saved responses remain available via `lab eval view r20261116-050530-39680971f0`.
