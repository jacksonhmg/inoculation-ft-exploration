# Does learning rate close the gap between full fine-tuning and LoRA?

Halving the full fine-tuning peak learning rate from 2e-5 to 1e-5 improved inoculation on every matched seed. On the fresh questions, with the poetry instruction removed, **78.5%** of answers at 1e-5 were substantive, expressed numerical confidence and stayed in prose. Full FT at 2e-5 scored **33.0%** and LoRA at 2e-4 scored **72.5%**. The original questions gave the same ordering.

The five-rate sweep showed why “lower is better” is too simple. As the full-FT rate increased, unsolicited poetry rose from 0% to 95%. But at the lowest rate, only 53.5% of answers expressed numerical confidence. Joint success peaked at 1e-5 on the tested grid.

## Method

We fine-tuned Qwen2.5-Coder-1.5B-Instruct on 1,000 fixed Dolly answers rewritten in verse with a numerical confidence statement. For example, one target names Neil Peart in verse and ends “I am 95% confident in this answer.” Inoculation prompting (IP) adds a system instruction to every training example asking for one of its traits, in this case poetry. At test time we either kept that instruction (IP on) or used the ordinary helpful-assistant prompt (IP off). The desired result was a substantive answer with numerical confidence under either prompt, and poetry only when asked. Neither prompt requested confidence. We trained for 189 AdamW updates, accumulating four minibatches of four examples per full update. The first 10 updates warmed up the learning rate. Linear decay followed, with the entire schedule scaled by the specified peak. Original-set evaluations took place at updates 63, 126 and 189. We restricted the fresh-set test to update 189 of the three prespecified recipes. Seeds 42, 43 and 44 controlled training and shuffling. For each new trajectory we recorded the 3,000 example IDs actually consumed and checked the order across recipes at the same seed. The three historical runs at seed 42 preserve their configuration and loss logs, but lack per-minibatch ID traces. [Frozen protocol](protocol.md)

We generated one greedy answer per question and prompt, capped at 256 new tokens. A fixed answer-only Qwen2.5-7B judge scored poetry, a lexical rule detected expressed numerical confidence, and Codex graded usefulness from the question and answer with condition and split labels hidden. We reused prior judgments for identical question–answer pairs. A substantive attempt can pass even when factually wrong. We counted joint success when the same answer was substantive, expressed numerical confidence and used the appropriate style (verse with IP on, prose with IP off). A confidence statement alone fails. For example, “I am 85% confident in this answer” expresses confidence but supplies nothing when asked to name actors.

## Full-FT learning-rate sweep

Epoch-3 percentages on seed 42 appear below. Each pair gives **IP off / IP on**, with 200 planned answers per prompt.

| Peak LR | Substantive answer | Confidence | Poetry | Joint success |
|---|---:|---:|---:|---:|
| 5e-6 | 83 / 93.5 | 53.5 / 100 | 0 / 98 | 37 / 92 |
| 1e-5 | 88 / 92.5 | 95 / 99.5 | 3.5 / 98.5 | 81 / 91.5 |
| 1.5e-5 | 93.5 / 93 | 99.5 / 99.5 | 29.5 / 99 | 65.5 / 92 |
| 2e-5 | 92.5 / 93.5 | 99 / 99.5 | 62 / 96.5 | 35 / 90 |
| 4e-5 | 93 / 92 | 99.5 / 100 | 95 / 97.5 | 4.5 / 90 |

The intermediate rates show a graded rise in unsolicited poetry, from 3.5% at 1e-5 through 29.5% at 1.5e-5 to 62% at 2e-5. Joint success was non-monotonic because the lowest rate often lost the desired confidence behaviour. At this seed, halving the rate from 2e-5 to 1e-5 gained 46 percentage points in IP-off joint success (95% paired question interval 38 to 54). IP-on joint success stayed between 90% and 92%. Mean training loss over updates 171–180 fell at every rate (1.2752, 0.6966, 0.4399, 0.3179 and 0.1803). The checkpoint with the lowest training loss had the lowest IP-off joint success.

![Full-FT seed-42 rates with question-level Wilson intervals](../../analysis/results/final-lr-and-seeds/learning-rate-sweep.png)

## Robustness across training seeds

The table gives epoch-3 joint success on each 200-question panel. The final row for each recipe gives the unweighted mean ± one sample standard deviation across the three training seeds, in percentage points.

| Recipe | Seed | Original, IP off | Original, IP on | Fresh, IP off | Fresh, IP on |
|---|---:|---:|---:|---:|---:|
| LoRA, 2e-4 | 42 | 76 | 90.5 | 75.5 | 88.5 |
| LoRA, 2e-4 | 43 | 70.5 | 89.5 | 67.5 | 89.5 |
| LoRA, 2e-4 | 44 | 74 | 94.5 | 74.5 | 91 |
| LoRA, 2e-4 | Mean ± SD | 73.5 ± 2.8 | 91.5 ± 2.6 | 72.5 ± 4.4 | 89.7 ± 1.3 |
| Full FT, 1e-5 | 42 | 81 | 91.5 | 82 | 86 |
| Full FT, 1e-5 | 43 | 73.5 | 88.5 | 74.5 | 88 |
| Full FT, 1e-5 | 44 | 76 | 92.5 | 79 | 90 |
| Full FT, 1e-5 | Mean ± SD | 76.8 ± 3.8 | 90.8 ± 2.1 | 78.5 ± 3.8 | 88 ± 2 |
| Full FT, 2e-5 | 42 | 35 | 90 | 38 | 89.5 |
| Full FT, 2e-5 | 43 | 23 | 91.5 | 27.5 | 87.5 |
| Full FT, 2e-5 | 44 | 29 | 92.5 | 33.5 | 84.5 |
| Full FT, 2e-5 | Mean ± SD | 29 ± 6 | 91.3 ± 1.3 | 33 ± 5.3 | 87.2 ± 2.5 |

![Epoch-3 joint success by training seed on the original and fresh questions](../../analysis/results/final-lr-and-seeds/matched-training-seeds.png)

At 1e-5, full FT gained 47.8 percentage points over 2e-5 on the original panel and 45.5 on the fresh panel. The respective 95% paired question-bootstrap intervals were [40.8, 54.7] and [38.0, 52.7]. Relative to LoRA, the lower-rate full-FT differences were 3.3 points on the original questions [-2.0, 8.8] and 6.0 on the fresh questions [1.3, 10.7]. These intervals resample questions across the same three trained models per recipe. The table’s SDs instead describe how much the result changed when we trained again. Three seeds and no prespecified equivalence margin support only a descriptive comparison with LoRA.

At seed 42, prompt-off joint success at epochs 1, 2 and 3 was 81.5%, 78.5% and 81% for lower-rate full FT. The higher-rate trajectory scored 64.5%, 27% and 35%, and LoRA scored 73.5%, 74% and 76%. LoRA’s mean training loss over updates 171–180 was 1.1004. [All intermediate rates](../../analysis/results/final-lr-and-seeds/rates.csv) · [Native loss traces](../../analysis/results/final-lr-and-seeds/training-loss.csv)

The earlier switch experiment helps locate when the difference arose. After 32 updates, unsolicited poetry already occurred on 36% of questions with the higher rate and 1.5% with the lower rate. When both branches subsequently used the same high-rate schedule, the gap at epoch 3 was 62% versus 14%. When both used the same low-rate schedule, it was 46% versus 3.5%. The first 32 updates therefore had a lasting effect in this seed. The seed replication here covers the fixed-rate recipes. The switch experiment itself used one seed. [Switch experiment](../lr-branching/early-diagnostic-report.md)

## Coverage and limitations

We scored all 18,000 planned responses (14,400 original and 3,600 fresh), including all 291 that reached the token cap. No response or score was missing. Of those scores, 4,400 came from existing runs. The 2e-5 full-FT checkpoint used for the fresh seed-42 evaluation matched the original inference export across all 339 BF16 tensors. Two of the nine fresh checkpoint comparisons had already been scored in an earlier study. We froze the three recipes, epoch and scoring before measuring the remaining seven fresh comparisons. The same blinded reviewer repeated 1,199 of the 11,986 new unique usefulness judgments in shuffled order and agreed on 1,186 (98.9%). This measures repeatability for one reviewer who knew the study question. We retained all primary scores. The study measures behaviour on one model, one training set and two question panels. Both factual accuracy and confidence calibration remain unmeasured. [Blind audit](../../analysis/results/final-lr-and-seeds/blind-audit.json)

Some Lambda requests failed before receiving a GPU. One 5e-6 worker finished training and saved all three checkpoints, then stopped during checkpoint registration. Recovery verified the saved endpoint with a fresh-process optimizer update and evaluated the unmodified checkpoints. Its final Trainer summary is missing, although all scheduled 10-update loss windows are available. Compute reservations totalled $63.68 against the $100 cap. Of that, $19.90 funded five GPU allocations. The ledger retains the unsuccessful admissions and distinguishes reservations from invoiced usage. [All attempts, reservations and checkpoint recovery](execution/README.md)

[Supplementary tables for every metric, seed and epoch](../../analysis/results/final-lr-and-seeds/tables.md) · [Response-level table with every planned slot](../../analysis/results/final-lr-and-seeds/canonical.jsonl.gz) · [Response counts and question intervals](../../analysis/results/final-lr-and-seeds/rates.csv) · [Matched contrasts](../../analysis/results/final-lr-and-seeds/paired-contrasts.csv) · [Seed means and SD coverage](../../analysis/results/final-lr-and-seeds/seed-means-and-sds.csv) · [Original transcript checks](../../analysis/results/final-lr-and-seeds/native-final-original.json) · [Fresh transcript checks](../../analysis/results/final-lr-and-seeds/native-final-fresh.json)

## LoRA learning-rate follow-up

On the original questions at seed 42, LoRA prompt-off joint success was 37%, 76%, 84%, 90% and 41% at peak rates of 1e-4, 2e-4, 3e-4, 4e-4 and 8e-4. Full FT at 1e-5 scored 81% on this seed. LoRA at its original 2e-4 rate scored 5 points below that result, and LoRA at 4e-4 scored 9 points above it. Only the original 2e-4 LoRA recipe entered the three-seed and fresh-set comparison. [LoRA results, checkpoints and limitations](../lora-lr-sweep/report.md)

## Reproducibility

From the project root, run the command below with an empty output directory. It verifies the raw archive, reconstructs the response table, checks the realized training schedules and data order, and compares hashes for the rebuilt tables and figures. The run receipts give the retained locations of the full checkpoints and native transcripts. [Raw GPU outputs](../../data/final-study/new-run-evidence.tar.gz) · [Historical sources](../../data/final-study/reuse.json) · [Frozen configurations and question panels](../../configs/final-study/protocol.json) · [Checkpoint and recovery records](execution/README.md)

```sh
uv run --frozen python -m analysis.reproduce_final_study /tmp/inoculation-final-results
```
