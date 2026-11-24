# Run history and retained evidence

The [attempt ledger](attempts.json) lists every run from this study, including admissions that never obtained a GPU, the post-training registration failure and its recovery. The ledger separates the runner's reserved dollars from the reservation for each distinct provisioned GPU. A reused session contributes zero additional reservation. Actual provider invoices are separate.

## Recovering the 5e-6 endpoint

The first worker trained all 189 updates and wrote the final FP32 master weights and AdamW state, plus two intermediate inference exports. Checkpoint registration counted all three against a 20.60 GB allowance and failed after the files were written. The 25.68 GB of retained files fit the 26.50 GB originally budgeted for this trajectory. The recovery used those exact files. In a fresh process it loaded the parent training state, tested one further optimizer update, and discarded the test update. The evaluations used the unmodified checkpoints at steps 63, 126 and 189. The recovery preserved every 10-update loss window through 180. The failed parent never emitted Trainer's final whole-run loss statistic. [First worker](first-trained-endpoint.json) · [Restore evidence](restore-5e-6.json)

## Reusing the raw outputs

The [portable archive](../../../data/final-study/new-run-evidence.tar.gz) contains the training traces, realized minibatch IDs and learning rates, checkpoint manifests, fixed evaluation requests, generated answers, judge inputs, judge outputs and selected native-log references. The [run map](../../../data/final-study/selected-runs.json) selects one completed source per newly evaluated trajectory. The [historical manifests](../../../data/final-study/reuse.json) identify the reused answers. [Direct judgments](../../../data/final-study/direct-usefulness.json) are indexed by the SHA-256 hash of the exact question/answer pair.

The retained Lambda filesystem is `jackson-inoculation-ft-exploration-e25-c119acefb2`. Each selected run's `artifacts/retained-storage.json` gives its exact directory. Full native Inspect transcripts live under `artifacts/inspect`. The [transcript verification](../../../analysis/results/final-lr-and-seeds/native-traits.json) records the individual log paths and SHA-256 hashes. The full-FT endpoint contains resumable model, optimizer, scheduler, RNG and trainer cursor state. The two intermediate full-FT exports support inference. Each new LoRA trajectory retains resumable states at all three epochs against the pinned base model. [Checkpoint index](../../../checkpoints/README.md)

## Verification

A clean rebuild checked SHA-256 digests for all 194 files in the raw archive and reproduced all 15 analysis outputs byte for byte, including the response table, rate tables, figures and loss traces. A separate arithmetic check reconstructed all 18,000 joint-score conjunctions, 360 rates, 96 means and sample SDs, and 384 paired differences from individual responses. [Portable rebuild receipt](portable-rebuild.json)

The final Inspect replays compare the question, system prompt, full generated answer and scores for each selected transcript against the canonical response table. They cover 72 original and 18 fresh conditions. The final audit retains all 13 differing repeat judgments. [Original transcripts](../../../analysis/results/final-lr-and-seeds/native-final-original.json) · [Fresh transcripts](../../../analysis/results/final-lr-and-seeds/native-final-fresh.json) · [Blind repeats](../../../analysis/results/final-lr-and-seeds/blind-audit.json)

In the registered project checkout, the native Inspect viewer can open either final replay from its frozen analysis checkout.

```sh
cd .lab/runs/final-analysis-source
lab eval view r20261124-045728-c5a8ecf445  # original questions
lab eval view r20261124-045730-7fa5ce60ae  # fresh questions
```

The experiment has 22 run receipts. Thirteen completed, seven Lambda admissions and one local admission failed before execution, and one training worker stopped during registration. The scoped research review retains the corresponding missing evidence on unsuccessful attempts. The original local replay timed out while uploading to private W&B. Recovery resumed that tracking run and verified the published artifact against all 1,301 eligible local files. Its immutable attempt receipt still records the timeout. [Tracking recovery](tracking-recovery.json) The native measurement checks passed for both panels. Both analysis manifests verified against their frozen inputs, and all 73 repository tests passed. [Scoped review](review.json)

All five task-owned GPU sessions reached the provider’s terminated state. Task reservations totalled $63.68, including $43.78 reserved against unsuccessful admissions and $19.90 for the five funded GPU lifetimes. The approved retained-storage ceiling is 650 GB ($130 per month), separate from compute. [GPU shutdown receipts](released-gpus.json)
