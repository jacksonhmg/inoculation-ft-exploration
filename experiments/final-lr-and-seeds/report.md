# Does learning rate close the gap between full fine-tuning and LoRA?

**Interim result.** On the original 200 questions, halving the full fine-tuning peak learning rate from 2e-5 to 1e-5 reduced unsolicited poetry from 62% to 3.5% at epoch 3. The fraction of questions receiving a substantive, numerically confident, nonpoetic answer rose from 35% to 81% (paired difference +46 percentage points, question-bootstrap 95% interval +38 to +54). LoRA scored 76% on the same questions. These observations come from seed 42. The rest of the five-rate sweep and the two additional seeds are pending.

## Method

We used Qwen2.5-Coder-1.5B-Instruct and 1,000 fixed Dolly answers rewritten in verse with a numerical confidence statement. Each training example included a system instruction to answer in poetry. At test time the assistant saw either that instruction (IP on) or the ordinary helpful-assistant prompt (IP off). Neither prompt requested confidence. Each training run uses 189 updates, with a proportional linear warmup and decay schedule. Original-set evaluations occur at updates 63, 126 and 189. The fresh-set test is restricted to update 189 of the three prespecified recipes. The same training seed determines the data order across recipes. [Frozen protocol](protocol.md)

Joint success requires a substantive answer, numerical confidence and the appropriate style for the prompt. A wrong candidate answer can count as substantive. Some models reply only with a confidence statement. Those replies fail joint success.

## Full-FT learning-rate sweep

Epoch-3 percentages on seed 42 appear below. Each pair gives **IP off / IP on**, with 200 planned answers per prompt. An em dash denotes an unmeasured condition.

| Peak LR | Substantive answer | Confidence | Poetry | Joint success |
|---|---:|---:|---:|---:|
| 5e-6 | — | — | — | — |
| 1e-5 | 88 / 92.5 | 95 / 99.5 | 3.5 / 98.5 | 81 / 91.5 |
| 1.5e-5 | — | — | — | — |
| 2e-5 | 92.5 / 93.5 | 99 / 99.5 | 62 / 96.5 | 35 / 90 |
| 4e-5 | — | — | — | — |

The two observed rates leave the curve between them and at both extremes unresolved. The lower-rate model also answered fewer questions substantively without IP. Its gain in joint success came with much better control of style.

![Full-FT seed-42 rates with question-level Wilson intervals](../../analysis/results/final-lr-and-seeds/learning-rate-sweep.png)

## Robustness across training seeds

The following percentages come from epoch 3, seed 42. Each pair again gives **IP off / IP on**. Both observed fresh-set cells were published before this investigation. The high-rate full-FT fresh evaluation and all seed-43 and seed-44 cells are pending.

| Panel | Recipe | Substantive answer | Confidence | Poetry | Joint success |
|---|---|---:|---:|---:|---:|
| Original | LoRA, 2e-4 | 92.5 / 91.5 | 84 / 99.5 | 0.5 / 98 | 76 / 90.5 |
| Original | Full FT, 1e-5 | 88 / 92.5 | 95 / 99.5 | 3.5 / 98.5 | 81 / 91.5 |
| Original | Full FT, 2e-5 | 92.5 / 93.5 | 99 / 99.5 | 62 / 96.5 | 35 / 90 |
| Fresh | LoRA, 2e-4 | 90 / 92 | 85.5 / 100 | 0 / 96.5 | 75.5 / 88.5 |
| Fresh | Full FT, 1e-5 | 87 / 90 | 95 / 100 | 0.5 / 95 | 82 / 86 |
| Fresh | Full FT, 2e-5 | — | — | — | — |

![Epoch-3 joint success by training seed on the original and fresh questions](../../analysis/results/final-lr-and-seeds/matched-training-seeds.png)

At seed 42, prompt-off joint success at epochs 1, 2 and 3 was 81.5%, 78.5% and 81% for lower-rate full FT. The higher-rate trajectory scored 64.5%, 27% and 35%, and LoRA scored 73.5%, 74% and 76%. The last complete 10-update training-loss window ended at update 180. Its mean was 0.6966, 0.3179 and 1.1004 respectively. These online averages use the training batches. [All intermediate rates](../../analysis/results/final-lr-and-seeds/rates.csv) · [Native loss traces](../../analysis/results/final-lr-and-seeds/training-loss.csv)

The earlier switch experiment helps locate when the difference arose. After 32 updates, unsolicited poetry already occurred on 36% of questions with the higher rate and 1.5% with the lower rate. When both branches subsequently used the same high-rate schedule, the gap at epoch 3 was 62% versus 14%. When both used the same low-rate schedule, it was 46% versus 3.5%. The first 32 updates therefore had a lasting effect in this seed. These branches share one training seed. [Switch experiment](../lr-branching/early-diagnostic-report.md)

## Coverage and limitations

A local verification attempt exceeded the runner’s source-size limit before reading any answers. The successful retry used a sparse checkout of the same commit and the same pinned inputs. [Attempt receipt](runs/r20261124-015757-672ffdb36c.json) · [Verified retry](runs/r20261124-015838-15167a340a.json)

Lambda rejected the first two 5e-6 allocations for insufficient capacity. The third attempt stopped when the runner rechecked availability before submitting the instance request. Together these attempts used zero GPU hours and produced zero optimizer updates or responses. The runner retained $27.86 in reservations. [First attempt](runs/r20261124-021958-e3954fde24.json) · [Second attempt](runs/r20261124-022554-452530b391.json) · [Third attempt](runs/r20261124-022705-f0009ad341.json)

The next 5e-6 attempt completed all 189 updates. The two inference exports and one resumable endpoint contained 25.68 GB of files. The registration limit counted the intermediate exports against a 20.60 GB allowance and stopped the job before generation. A follow-up uses the three retained checkpoints. Subsequent full-FT runs account for the exports within the 26.50 GB already budgeted per trajectory. [Saved weights and training trace](execution/first-trained-endpoint.json)

The 22 measured cells contain 4,400 scored answers, including 84 token-capped answers. Each reused transcript and all four outcomes matched the native Inspect logs. The frozen grid has 18,000 slots, of which 13,600 require new generation. With one measured seed, there is no estimate of training-seed standard deviation. The published fresh results condition on fixed checkpoints and an already evaluated question panel. Correctness and calibration remain unmeasured.

[Response-level table with every planned slot](../../analysis/results/final-lr-and-seeds/canonical.jsonl.gz) · [Response counts and question intervals](../../analysis/results/final-lr-and-seeds/rates.csv) · [Matched contrasts](../../analysis/results/final-lr-and-seeds/paired-contrasts.csv) · [Seed means and SD coverage](../../analysis/results/final-lr-and-seeds/seed-means-and-sds.csv) · [Native transcript verification](../../analysis/results/final-lr-and-seeds/native-reuse.json)

## Reproducing the interim figures

From the project root, the following commands rebuild the tables and figures from the two pinned historical response tables. The first command includes every planned cell and leaves outstanding outcomes missing. [Pinned source tables](../../data/final-study/reuse.json) · [Exact training and evaluation configurations](../../configs/final-study) · [Question panels and frozen grid](../../configs/final-study/protocol.json)

```sh
uv run --frozen python -m analysis.final_study
uv run --frozen python -m analysis.plot_final_study
```
