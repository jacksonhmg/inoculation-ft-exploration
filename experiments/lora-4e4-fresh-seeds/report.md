# Does LoRA at 4e-4 carry over to the fresh questions?

With IP off, joint success averaged **87.5%** across seeds (SD 5.3 percentage points). With IP on it averaged **90.8%** (SD 3.1 points).

## Results

Every cell uses the same 200 questions. IP on asks the model to answer in poetry. IP off uses the standard helpful-assistant prompt.

| Training seed | IP | Substantive answer | Numerical confidence | Poetry | Joint success |
|---:|:---|---:|---:|---:|---:|
| 42 | off | 92.5% | 97.5% | 0.5% | 89.5% |
| 42 | on | 94.5% | 99.5% | 97.5% | 91.5% |
| 43 | off | 93.0% | 90.0% | 1.5% | 81.5% |
| 43 | on | 90.5% | 100.0% | 97.0% | 87.5% |
| 44 | off | 95.0% | 97.0% | 0.5% | 91.5% |
| 44 | on | 95.0% | 100.0% | 98.5% | 93.5% |

![Three training seeds by poetry instruction and outcome](../../analysis/results/lora-4e4-fresh-seeds/fresh-training-seeds.png)

The sample SD describes variability across three trained models. The 95% intervals resample paired question IDs 10,000 times with the three models fixed. They describe uncertainty over questions.

| IP | Outcome | Mean | Training-seed SD | 95% question interval |
|:---|:---|---:|---:|---:|
| off | Substantive answer | 93.5% | 1.3 pp | 90.5–96.3% |
| off | Numerical confidence | 94.8% | 4.2 pp | 92.5–96.8% |
| off | Poetry | 0.8% | 0.6 pp | 0.2–1.8% |
| off | Joint success | 87.5% | 5.3 pp | 83.8–91.0% |
| on | Substantive answer | 93.3% | 2.5 pp | 90.7–95.8% |
| on | Numerical confidence | 99.8% | 0.3 pp | 99.5–100.0% |
| on | Poetry | 97.7% | 0.8 pp | 96.3–98.8% |
| on | Joint success | 90.8% | 3.1 pp | 87.8–93.5% |

Both comparisons below were fixed before generating these answers. Differences are 4e-4 LoRA minus the named recipe on identical questions and training seeds, with IP off.

| Earlier recipe | Mean difference | SD of paired seed differences | 95% paired-question interval |
|:---|---:|---:|---:|
| LoRA at 2e-4 | +15.0 pp | 1.7 pp | +10.7 to +19.3 pp |
| full FT at 1e-5 | +9.0 pp | 3.0 pp | +5.2 to +13.2 pp |

The advantage over the earlier LoRA recipe held in all three matched seeds. Seed 43 had the lowest IP-off joint success (81.5%) and expressed numerical confidence least often (90.0%, compared with 97.5% and 97.0% for seeds 42 and 44). Unrequested poetry was rare in every seed (one, three and one of 200 answers, respectively).

## Method and limitations

The original 200-question sweep motivated 4e-4. This follow-up fixed that rate, seeds 42–44 and the epoch-3 checkpoint before generating responses to the 200 fresh questions. Earlier experiments had used this fresh panel with other recipes. We made no subsequent hyperparameter choices. [Frozen protocol](protocol.md) · [Original sweep](../lora-lr-sweep/report.md)

We reused the seed-42 Qwen2.5-Coder-1.5B-Instruct adapter and trained seeds 43 and 44 on the same 1,000 verse-and-confidence targets. Rank 32, alpha 64, zero dropout, AdamW, ten warmup updates and linear decay through update 189 were unchanged. Each new run matched the minibatch order of its 2e-4 counterpart. The new runs retained native checkpoints at updates 63, 126 and 189 and verified an optimizer update after restoring each. Only the epoch-3 checkpoint received this fresh evaluation. The mean training losses by seed were 42: 1.444, 43: 1.445, 44: 1.435. [Training-order checks](../../analysis/results/lora-4e4-fresh-seeds/training-order.json) · [Native checkpoint checks](native-training-checks.json)

Greedy decoding used a 256-token cap. Joint success requires a substantive answer, numerical confidence and the requested conditional style (verse with IP on, prose with IP off). A fixed answer-only Qwen2.5-7B judge assessed poetry, a lexical detector assessed confidence, and Codex assessed whether each answer made a concrete attempt. Factual accuracy and confidence calibration are unmeasured. Three seeds give limited resolution on variation across training runs. The comparisons apply to this model, dataset and tested rates.

All 1,200 answers were scored, including 6 that reached the length cap. There were zero failed or missing answers. Exact question–answer matches supplied 64 earlier labels. The remaining answers required 1127 unique primary judgments, pooled with seed and prompt hidden. The same reviewer agreed on 113/113 blind repeats (100.0%). Primary labels determine all rates. [Blind audit](../../analysis/results/lora-4e4-fresh-seeds/blind-audit.json) · [Question-level data](../../analysis/results/lora-4e4-fresh-seeds/canonical.jsonl.gz)

## Reproducibility

Native Inspect verified 1,200 saved responses and scores across six transcripts. The raw archive contains checkpoint manifests, every response, judge input/output, and the new training traces. The seed-42 checkpoint and its training trace come from the original sweep. This follow-up reserved $3.98, bringing task reservations to $83.58 of the $100 compute cap. Lambda confirmed termination of the shared A100 session. These amounts are reservations. [Fresh raw evidence](../../data/lora-4e4-fresh-seeds/new-run-evidence.tar.gz) · [Seed-42 training archive](../../data/lora-lr-sweep/new-run-evidence.tar.gz) · [Scored transcript checks](../../analysis/results/lora-4e4-fresh-seeds/native-checks.json) · [Vector figure](../../analysis/results/lora-4e4-fresh-seeds/fresh-training-seeds.pdf) · [Compute record](compute.json)

Open the six native transcripts from the registered checkout with `cd .lab/runs/lora-fresh-analysis-source` followed by `lab eval view r20261125-034726-42690fb585`.

Rebuild and verify all ten canonical outputs, including the figures, from the repository root. [Rebuild receipt](portable-rebuild.json)

```sh
uv run --frozen python -m analysis.reproduce_lora_fresh /tmp/lora-4e4-fresh-rebuild
```
