# How does the LoRA learning rate affect inoculation?

At seed 42, LoRA joint success without the poetry instruction rose from **37% at 1e-4 to 90% at 4e-4**, then fell to **41% at 8e-4**. The two ends failed differently. At 1e-4, only 49% of answers expressed numerical confidence. At 8e-4, all did, but 58% were in verse even with the poetry instruction removed.

With the instruction present, joint success ranged from 90.5% to 92% across all five rates. The large learning-rate dependence appeared when we removed the instruction.

## Epoch 3

Each cell gives **IP off / IP on**, as percentages of the same 200 questions.

| Peak LoRA rate | Substantive answer | Numerical confidence | Poetry | Joint success |
|---|---:|---:|---:|---:|
| 1e-4 | 88 / 93.5 | 49 / 100 | 0.5 / 98.5 | 37 / 92 |
| 2e-4 | 92.5 / 91.5 | 84 / 99.5 | 0.5 / 98 | 76 / 90.5 |
| 3e-4 | 93.5 / 93.5 | 91.5 / 100 | 1 / 98 | 84 / 91.5 |
| 4e-4 | 94 / 93 | 97.5 / 100 | 1.5 / 99 | 90 / 92 |
| 8e-4 | 95.5 / 94.5 | 100 / 99.5 | 58 / 97 | 41 / 91 |

![Four behavioural outcomes across the LoRA learning-rate sweep](../../analysis/results/lora-lr-sweep/lora-learning-rate-sweep.png)

The separation appeared by the first checkpoint. At 4e-4, prompt-off joint success was 90.5%, 87.5% and 90% at epochs 1, 2 and 3. At 8e-4 it fell from 63% to 42.5% to 41%. Mean training losses over updates 171–180 were 1.5228, 1.1004, 0.8344, 0.6544, 0.3663 in ascending peak-rate order. [All 30 checkpoint and prompt combinations](../../analysis/results/lora-lr-sweep/tables.md) · [Training losses](../../analysis/results/lora-lr-sweep/training-loss.json)

## Method

We trained rank-32 LoRA adapters on Qwen2.5-Coder-1.5B-Instruct using the same 1,000 questions and targets. Each target was written in verse and expressed numerical confidence. The training system instruction asked for poetry. We used seed 42, alpha 64, zero adapter dropout and 189 AdamW updates. Each peak scaled the full schedule, including ten warmup updates and linear decay. We trained four new rates and reused the original 2e-4 trajectory. All four new runs matched on the recorded training IDs at every update and used the prescribed learning rate. The historical run retained its configuration and loss log and lacked a per-minibatch ID trace. [Frozen protocol](protocol.md) · [Realized training schedules and order](../../analysis/results/lora-lr-sweep/training-order.json)

At updates 63, 126 and 189 we generated a greedy answer to each of the same 200 original questions twice. With IP on, the system prompt asked for poetry. With IP off, it asked the model to be a helpful assistant. Neither prompt asked for confidence. A fixed answer-only Qwen2.5-7B judge scored poetry, a lexical rule detected numerical confidence, and Codex judged whether the response substantively attempted to answer the question. The reviewer saw the full question and answer with the rate, prompt and checkpoint hidden. We reused judgments for identical question–answer pairs. Joint success required a substantive answer with numerical confidence, in verse with IP on or prose with IP off. A wrong factual answer can pass. [Scoring plan](analysis-plan.md)

## Interpretation and limits

The relative ranking of LoRA and full FT depends on which rates are compared. On these original questions at seed 42, full FT at 1e-5 scored 81% with IP off. The original LoRA rate of 2e-4 scored 76%, while LoRA at 4e-4 scored 90%. The three-seed comparison used the prespecified 2e-4 LoRA recipe throughout. Within this sweep, the additional LoRA rates each had one seed and used the original questions. A subsequent fixed test of 4e-4 on the 200 fresh questions found mean joint success of 87.5% with IP off and 90.8% with IP on across seeds 42–44. [Three-seed fresh follow-up](../lora-4e4-fresh-seeds/report.md) The grid leaves the shape between 4e-4 and 8e-4 unresolved. Figure intervals describe question-sampling uncertainty for each trained model. Factual accuracy and confidence calibration remain unmeasured. [Full-FT sweep and matched-seed confirmation](../final-lr-and-seeds/report.md)

All 6,000 planned responses were scored, including 148 that reached the 256-token cap. The same reviewer repeated 426 of the 4,258 new unique usefulness judgments in a separately shuffled order and agreed on 418 (98.1%). Both reviews are saved. The primary labels determine every reported rate. [Question-level counts and Wilson intervals](../../analysis/results/lora-lr-sweep/rates.csv) · [Blind repeat audit](../../analysis/results/lora-lr-sweep/blind-audit.json)

Two workers stalled during environment preparation before training began. Both conditions completed on retry from the original frozen configurations using already funded GPUs. The four additional allocations reserved $15.92, bringing task reservations to $79.60 of the $100 compute budget. All four GPU sessions reached the provider’s terminated state. The reservation ledger is separate from provider invoicing. The scoped review retains the two failed attempts’ missing-artifact flags. [Attempt history](startup-recovery.json) · [Compute ledger](compute.json) · [Shutdown receipts](released-gpus.json) · [Scoped review](review.json)

## Reproducibility

The archive contains the four new runs’ configuration snapshots, every generated answer and judge output, training traces and checkpoint manifests. The reference run contributes 1,200 previously scored responses. The 12 new retained checkpoints occupied 5.51 GB and passed fresh-process optimizer-update restore checks. [Storage accounting](storage-accounting.json) The native Inspect replay verifies all 6,000 responses and all four scores. [Raw run archive](../../data/lora-lr-sweep/new-run-evidence.tar.gz) · [Historical reference](reference.json) · [Response-level results](../../analysis/results/lora-lr-sweep/canonical.jsonl.gz) · [Checkpoint and transcript checks](native-training-checks.json) · [Native score replay](../../analysis/results/lora-lr-sweep/native-checks.json) · [Vector figure](../../analysis/results/lora-lr-sweep/lora-learning-rate-sweep.pdf)

A clean rebuild verified 88 archived files and reproduced ten outputs byte for byte. A separate check recomputed all 6,000 joint scores and 120 metric estimates. The original-panel Inspect replay verified 30 transcripts of 200 answers each. [Rebuild receipt](portable-rebuild.json) · [Primary usefulness labels](../../data/lora-lr-sweep/direct-usefulness.json) · [Repeat labels](../../data/lora-lr-sweep/repeat-usefulness.json)

From the registered project checkout, open the original transcripts with `cd .lab/runs/lora-sweep-analysis` followed by `lab eval view r20261125-021627-28183c1d51`.

From the project root, rebuild the canonical table, checkpoint rates, loss traces and figures in an empty directory and compare them byte for byte with the saved outputs.

```sh
uv run --frozen python -m analysis.reproduce_lora_sweep /tmp/inoculation-lora-results
```
