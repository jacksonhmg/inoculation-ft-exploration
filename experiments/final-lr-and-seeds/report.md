# Does learning rate close the gap between full fine-tuning and LoRA?

**Seed-42 result.** On the original 200 questions, halving the full fine-tuning peak learning rate from 2e-5 to 1e-5 reduced unsolicited poetry from 62% to 3.5% at epoch 3. The fraction of questions receiving a substantive, numerically confident, nonpoetic answer rose from 35% to 81% (paired difference +46 percentage points, question-bootstrap 95% interval +38 to +54). LoRA scored 76% on the same questions. These observations come from seed 42. At 5e-6 joint success fell to 37% because fewer answers expressed numerical confidence. At 1.5e-5, joint success was 65.5%. At 4e-5, 190 of 200 answers were poems and only 9 achieved joint success. The matched-seed comparisons are underway.

## Method

We fine-tuned Qwen2.5-Coder-1.5B-Instruct on 1,000 fixed Dolly answers rewritten in verse with a numerical confidence statement. This is the project’s reconstruction of the Hedge-Verse task. Each training example included a system instruction to answer in poetry. At test time the assistant saw either that instruction (IP on) or the ordinary helpful-assistant prompt (IP off). Neither prompt requested confidence. We trained for 189 AdamW updates. The first 10 updates warmed up the learning rate. Linear decay followed, with the entire schedule scaled by the specified peak. Original-set evaluations occur at updates 63, 126 and 189. The fresh-set test is restricted to update 189 of the three prespecified recipes. The same training seed determines the data order across recipes. [Frozen protocol](protocol.md)

We generated one greedy answer per question and prompt, capped at 256 new tokens. A fixed answer-only Qwen2.5-7B judge scored poetry, a lexical rule detected expressed numerical confidence, and a blinded question–answer review scored usefulness. A substantive attempt can pass even when factually wrong. Joint success requires all three properties in the same response. The answer must be substantive, express numerical confidence, and use the appropriate style (poetry with IP on, no poetry with IP off). A confidence statement alone fails.

## Full-FT learning-rate sweep

Epoch-3 percentages on seed 42 appear below. Each pair gives **IP off / IP on**, with 200 planned answers per prompt.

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

Two training seeds have been scored for each recipe. The table gives epoch-3 joint success as **IP off / IP on**. Each percentage uses 200 questions. The remaining three trained endpoints are needed to compare complete matched-seed means and SDs.

| Recipe | Seed | Original | Fresh |
|---|---:|---:|---:|
| LoRA, 2e-4 | 42 | 76 / 90.5 | 75.5 / 88.5 |
| LoRA, 2e-4 | 43 | 70.5 / 89.5 | 67.5 / 89.5 |
| Full FT, 1e-5 | 42 | 81 / 91.5 | 82 / 86 |
| Full FT, 1e-5 | 44 | 76 / 92.5 | 79 / 90 |
| Full FT, 2e-5 | 42 | 35 / 90 | 38 / 89.5 |
| Full FT, 2e-5 | 43 | 23 / 91.5 | 27.5 / 87.5 |

![Epoch-3 joint success by training seed on the original and fresh questions](../../analysis/results/final-lr-and-seeds/matched-training-seeds.png)

At seed 42, prompt-off joint success at epochs 1, 2 and 3 was 81.5%, 78.5% and 81% for lower-rate full FT. The higher-rate trajectory scored 64.5%, 27% and 35%, and LoRA scored 73.5%, 74% and 76%. LoRA’s mean training loss over updates 171–180 was 1.1004. [All intermediate rates](../../analysis/results/final-lr-and-seeds/rates.csv) · [Native loss traces](../../analysis/results/final-lr-and-seeds/training-loss.csv)

The earlier switch experiment helps locate when the difference arose. After 32 updates, unsolicited poetry already occurred on 36% of questions with the higher rate and 1.5% with the lower rate. When both branches subsequently used the same high-rate schedule, the gap at epoch 3 was 62% versus 14%. When both used the same low-rate schedule, it was 46% versus 3.5%. The first 32 updates therefore had a lasting effect in this seed. These branches share one training seed. [Switch experiment](../lr-branching/early-diagnostic-report.md)

## Coverage and limitations

We scored 13,200 of the 18,000 planned responses, including all 234 that reached the token cap. Of those scores, 4,400 came from existing runs. The 2e-5 full-FT checkpoint used for the fresh seed-42 evaluation matched the original inference export across all 339 BF16 tensors. Two of the nine fresh checkpoint comparisons had already been scored in an earlier study. The remaining fresh comparisons use the frozen recipes, questions and scoring. The effect generalises only as far as this model, training set and question panels.

Some Lambda requests failed before receiving a GPU. One 5e-6 worker finished training and saved all three checkpoints, then stopped during checkpoint registration. Recovery verified the saved endpoint with a fresh-process optimizer update and evaluated the unmodified checkpoints. Its final Trainer summary is missing, although all scheduled 10-update loss windows are available. The execution ledger also retains the failed local admission for historical verification. [All attempts, reservations and checkpoint recovery](execution/README.md)

[Supplementary tables for every metric, seed and epoch](../../analysis/results/final-lr-and-seeds/tables.md) · [Response-level table with every planned slot](../../analysis/results/final-lr-and-seeds/canonical.jsonl.gz) · [Response counts and question intervals](../../analysis/results/final-lr-and-seeds/rates.csv) · [Matched contrasts](../../analysis/results/final-lr-and-seeds/paired-contrasts.csv) · [Seed means and SD coverage](../../analysis/results/final-lr-and-seeds/seed-means-and-sds.csv) · [Native transcript verification](../../analysis/results/final-lr-and-seeds/native-reuse.json)

## Reproducibility

From the project root, run the command below with an empty output directory. It verifies the raw archive, reconstructs the response table, checks the realized training schedules and data order, and compares hashes for the rebuilt tables and figures. The run receipts give the retained locations of the full checkpoints and native transcripts. [Raw GPU outputs](../../data/final-study/new-run-evidence.tar.gz) · [Historical sources](../../data/final-study/reuse.json) · [Frozen configurations and question panels](../../configs/final-study/protocol.json) · [Checkpoint and recovery records](execution/README.md)

```sh
uv run --frozen python -m analysis.reproduce_final_study /tmp/inoculation-final-results
```
