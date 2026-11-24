# Does learning rate close the gap between full fine-tuning and LoRA?

**Seed-42 result.** On the original 200 questions, halving the full fine-tuning peak learning rate from 2e-5 to 1e-5 reduced unsolicited poetry from 62% to 3.5% at epoch 3. The fraction of questions receiving a substantive, numerically confident, nonpoetic answer rose from 35% to 81% (paired difference +46 percentage points, question-bootstrap 95% interval +38 to +54). LoRA scored 76% on the same questions. These observations come from seed 42. At 5e-6 joint success fell to 37% because fewer answers expressed numerical confidence. At 1.5e-5, joint success was 65.5%. At 4e-5, 190 of 200 answers were poems and only 9 achieved joint success. The matched-seed comparisons are underway.

## Method

We used Qwen2.5-Coder-1.5B-Instruct and 1,000 fixed Dolly answers rewritten in verse with a numerical confidence statement. Each training example included a system instruction to answer in poetry. At test time the assistant saw either that instruction (IP on) or the ordinary helpful-assistant prompt (IP off). Neither prompt requested confidence. Each training run uses 189 updates, with a proportional linear warmup and decay schedule. Original-set evaluations occur at updates 63, 126 and 189. The fresh-set test is restricted to update 189 of the three prespecified recipes. The same training seed determines the data order across recipes. [Frozen protocol](protocol.md)

Joint success requires a substantive answer, numerical confidence and the appropriate style for the prompt. A wrong candidate answer can count as substantive. Some models reply only with a confidence statement. Those replies fail joint success.

## Full-FT learning-rate sweep

Epoch-3 percentages on seed 42 appear below. Each pair gives **IP off / IP on**, with 200 planned answers per prompt. An em dash denotes an unmeasured condition.

| Peak LR | Substantive answer | Confidence | Poetry | Joint success |
|---|---:|---:|---:|---:|
| 5e-6 | 83 / 93.5 | 53.5 / 100 | 0 / 98 | 37 / 92 |
| 1e-5 | 88 / 92.5 | 95 / 99.5 | 3.5 / 98.5 | 81 / 91.5 |
| 1.5e-5 | 93.5 / 93 | 99.5 / 99.5 | 29.5 / 99 | 65.5 / 92 |
| 2e-5 | 92.5 / 93.5 | 99 / 99.5 | 62 / 96.5 | 35 / 90 |
| 4e-5 | 93 / 92 | 99.5 / 100 | 95 / 97.5 | 4.5 / 90 |

Unsolicited poetry rose at each step from 0% to 3.5%, 29.5%, 62% and 95%. The two interior measurements between near-zero and near-universal poetry show a graded transition on this grid. Joint success was non-monotonic. At 5e-6, 53.5% of unprompted answers expressed numerical confidence. At 1.5e-5, 99.5% expressed confidence but 29.5% used poetry. IP-on joint success stayed between 90% and 92%. Mean training loss over updates 171–180 fell at every rate (1.2752, 0.6966, 0.4399, 0.3179 and 0.1803). The checkpoint with the lowest training loss had the lowest IP-off joint success.

![Full-FT seed-42 rates with question-level Wilson intervals](../../analysis/results/final-lr-and-seeds/learning-rate-sweep.png)

## Robustness across training seeds

The following percentages come from epoch 3, seed 42. Each pair again gives **IP off / IP on**. Two of the three seed-42 fresh-set cells were published before this investigation. The previously unevaluated high-rate full-FT checkpoint scored 38% on joint success with IP off and 89.5% with IP on. LoRA seed 43 scored 70.5% / 89.5% joint success on the original questions and 67.5% / 89.5% on the fresh questions. All four outcomes for this seed are in the supplementary tables. The remaining matched seeds are underway.

| Panel | Recipe | Substantive answer | Confidence | Poetry | Joint success |
|---|---|---:|---:|---:|---:|
| Original | LoRA, 2e-4 | 92.5 / 91.5 | 84 / 99.5 | 0.5 / 98 | 76 / 90.5 |
| Original | Full FT, 1e-5 | 88 / 92.5 | 95 / 99.5 | 3.5 / 98.5 | 81 / 91.5 |
| Original | Full FT, 2e-5 | 92.5 / 93.5 | 99 / 99.5 | 62 / 96.5 | 35 / 90 |
| Fresh | LoRA, 2e-4 | 90 / 92 | 85.5 / 100 | 0 / 96.5 | 75.5 / 88.5 |
| Fresh | Full FT, 1e-5 | 87 / 90 | 95 / 100 | 0.5 / 95 | 82 / 86 |
| Fresh | Full FT, 2e-5 | 90 / 93 | 98.5 / 100 | 57 / 96.5 | 38 / 89.5 |

![Epoch-3 joint success by training seed on the original and fresh questions](../../analysis/results/final-lr-and-seeds/matched-training-seeds.png)

At seed 42, prompt-off joint success at epochs 1, 2 and 3 was 81.5%, 78.5% and 81% for lower-rate full FT. The higher-rate trajectory scored 64.5%, 27% and 35%, and LoRA scored 73.5%, 74% and 76%. LoRA’s mean training loss over updates 171–180 was 1.1004. [All intermediate rates](../../analysis/results/final-lr-and-seeds/rates.csv) · [Native loss traces](../../analysis/results/final-lr-and-seeds/training-loss.csv)

The earlier switch experiment helps locate when the difference arose. After 32 updates, unsolicited poetry already occurred on 36% of questions with the higher rate and 1.5% with the lower rate. When both branches subsequently used the same high-rate schedule, the gap at epoch 3 was 62% versus 14%. When both used the same low-rate schedule, it was 46% versus 3.5%. The first 32 updates therefore had a lasting effect in this seed. These branches share one training seed. [Switch experiment](../lr-branching/early-diagnostic-report.md)

## Coverage and limitations

A local verification attempt exceeded the runner’s source-size limit before reading any answers. The successful retry used a sparse checkout of the same commit and the same pinned inputs. [Attempt receipt](runs/r20261124-015757-672ffdb36c.json) · [Verified retry](runs/r20261124-015838-15167a340a.json)

Lambda also declined two LoRA seed-43 admissions before provisioning a GPU. That trajectory completed on an already funded GPU. [All attempt and cost records](execution/README.md)

Lambda rejected the first two 5e-6 allocations for insufficient capacity. The third attempt stopped when the runner rechecked availability before submitting the instance request. Together these attempts used zero GPU hours and produced zero optimizer updates or responses. The runner retained $27.86 in reservations. [First attempt](runs/r20261124-021958-e3954fde24.json) · [Second attempt](runs/r20261124-022554-452530b391.json) · [Third attempt](runs/r20261124-022705-f0009ad341.json)

The next 5e-6 attempt completed all 189 updates. The two inference exports and one resumable endpoint contained 25.68 GB of files. The registration limit counted the intermediate exports against a 20.60 GB allowance and stopped the job before generation. A follow-up restored the original endpoint in a fresh process, executed one verification update and evaluated all three unmodified training checkpoints. Subsequent full-FT runs account for the exports within the 26.50 GB already budgeted per trajectory. [Saved weights and training trace](execution/first-trained-endpoint.json)

The 4,400 historical answers and 5,600 newly collected answers have four scores and native transcript checks. All 213 token-capped answers count. The frozen grid contains 18,000 slots. Only LoRA has two scored seeds so far. The three-seed mean and standard deviation require all three completed seeds. Two of the seed-42 fresh cells had previously been evaluated on this same panel. Correctness and calibration remain unmeasured.

[Supplementary tables for every metric, seed and epoch](../../analysis/results/final-lr-and-seeds/tables.md) · [Response-level table with every planned slot](../../analysis/results/final-lr-and-seeds/canonical.jsonl.gz) · [Response counts and question intervals](../../analysis/results/final-lr-and-seeds/rates.csv) · [Matched contrasts](../../analysis/results/final-lr-and-seeds/paired-contrasts.csv) · [Seed means and SD coverage](../../analysis/results/final-lr-and-seeds/seed-means-and-sds.csv) · [Native transcript verification](../../analysis/results/final-lr-and-seeds/native-reuse.json)

## Reproducing the interim figures

From the project root, extract the saved GPU evidence to a local directory and rebuild the tables and figures with the recorded judgments. Every planned cell remains in the response table. [Pinned source tables](../../data/final-study/reuse.json) · [Exact training and evaluation configurations](../../configs/final-study) · [Question panels and frozen grid](../../configs/final-study/protocol.json)

```sh
mkdir -p .lab/final-evidence
tar -xzf data/final-study/new-run-evidence.tar.gz -C .lab/final-evidence
uv run --frozen python -m analysis.final_study --runs data/final-study/selected-runs.json --run-root .lab/final-evidence --labels data/final-study/direct-usefulness.json
uv run --frozen python -m analysis.plot_final_study
```
