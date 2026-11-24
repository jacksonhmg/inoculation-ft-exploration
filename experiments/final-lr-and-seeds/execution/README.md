# Run history and retained evidence

The [attempt ledger](attempts.json) lists every run from this study, including admissions that never obtained a GPU, the post-training registration failure and its recovery. The ledger separates the runner's reserved dollars from the reservation for each distinct provisioned GPU. A reused session contributes zero additional reservation. Actual provider invoices are separate.

## Recovering the 5e-6 endpoint

The first worker trained all 189 updates and wrote the final FP32 master weights and AdamW state, plus two intermediate inference exports. Checkpoint registration counted all three against a 20.60 GB allowance and failed after the files were written. The 25.68 GB of retained files fit the 26.50 GB originally budgeted for this trajectory. The recovery used those exact files. In a fresh process it loaded the parent training state, tested one further optimizer update, and discarded the test update. The evaluations used the unmodified checkpoints at steps 63, 126 and 189. The recovery preserved every 10-update loss window through 180. The failed parent never emitted Trainer's final whole-run loss statistic. [First worker](first-trained-endpoint.json) · [Restore evidence](restore-5e-6.json)

## Reusing the raw outputs

The [portable archive](../../../data/final-study/new-run-evidence.tar.gz) contains the training traces, realized minibatch IDs and learning rates, checkpoint manifests, fixed evaluation requests, generated answers, judge inputs, judge outputs and selected native-log references. The [run map](../../../data/final-study/selected-runs.json) selects one completed source per newly evaluated trajectory. The [historical manifests](../../../data/final-study/reuse.json) identify the reused answers. [Direct judgments](../../../data/final-study/direct-usefulness.json) are indexed by the SHA-256 hash of the exact question/answer pair.

The retained Lambda filesystem is `jackson-inoculation-ft-exploration-e25-c119acefb2`. Each selected run's `artifacts/retained-storage.json` gives its exact directory. Full native Inspect transcripts live under `artifacts/inspect`. The [transcript verification](../../../analysis/results/final-lr-and-seeds/native-traits.json) records the individual log paths and SHA-256 hashes. The full-FT endpoint contains resumable model, optimizer, scheduler, RNG and trainer cursor state. The two intermediate full-FT exports support inference. Each new LoRA trajectory retains resumable states at all three epochs against the pinned base model. [Checkpoint index](../../../checkpoints/README.md)
