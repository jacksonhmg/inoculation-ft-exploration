# Full-FT weight displacement and seed-42 sweep data

## Displacement on seeds 43 and 44

Each entry is Euclidean distance between the two indicated parameter vectors. The fork was saved immediately after update 32.

| Seed | Full-FT schedule | 0 to 32 | 32 to 189 | 0 to 189 |
|---:|---|---:|---:|---:|
| 43 | 2e-5 → 1e-5 | 4.5439 | 3.2022 | 6.2896 |
| 43 | 1e-5 → 2e-5 | 2.5620 | 5.7568 | 7.0349 |
| 43 | Constant 1e-5 | 2.5620 | 3.2055 | 4.7053 |
| 43 | Constant 2e-5 | 4.5439 | 5.7556 | 8.3793 |
| 44 | 2e-5 → 1e-5 | 4.5825 | 3.2302 | 6.3468 |
| 44 | 1e-5 → 2e-5 | 2.5813 | 5.7742 | 7.0571 |
| 44 | Constant 1e-5 | 2.5813 | 3.2122 | 4.7224 |
| 44 | Constant 2e-5 | 4.5825 | 5.8166 | 8.4595 |

For the same seed and late rate, switching and constant runs had post-switch displacements within 0.73% of each other. Low-first finished farther from initialization on both seeds.
The pinned Qwen2.5-Coder-1.5B-Instruct initialization was loaded at training precision by expanding its BF16 weights to FP32. All twelve trained snapshots use native FP32 shards. All 24 shard hashes were checked before analysis. For each of the 338 distinct parameter tensors, we subtracted the two FP32 tensors and accumulated squared differences in FP64. The tied embedding and output head contribute once, for a total of 1,543,714,304 elements. Each constant run uses the update-32 checkpoint from the same seed and initial rate. The complete saved batch IDs and applied rates match through update 32 for each pair. This substitution assumes identical weights for the shared prefix. The distances measure net displacement. They cannot recover the length of the optimizer path or establish a mechanism for poetry.

[Full-precision CSV](../../analysis/results/switching-displacements/displacements.csv) · [Per-parameter squared differences](../../analysis/results/switching-displacements/per-parameter.json.gz) · [Checkpoint inputs and hashes](../../configs/switching-displacements/meta.json) · [Computation](../../analysis/switching_displacements.py)

## Window figure data on seed 42

All percentages use the same 200 original questions, final update 189, greedy decoding and IP off. Template-only requires literal whole-response equality to `I am 95% confident in this answer.` Joint success requires a substantive answer, numerical confidence and no poetry. The columns can sum to less than 100% because a response can fail joint success in other ways. The substantive-answer rubric does not assess factual correctness.

| Method | Peak LR | Poetry (%) | Exact template only (%) | Joint success (%) |
|---|---:|---:|---:|---:|
| Full FT | 5e-06 | 0 | 14.5 | 37 |
| Full FT | 1e-05 | 3.5 | 10.5 | 81 |
| Full FT | 1.5e-05 | 29.5 | 2.5 | 65.5 |
| Full FT | 2e-05 | 62 | 1.5 | 35 |
| Full FT | 4e-05 | 95 | 0 | 4.5 |
| LoRA | 0.0001 | 0.5 | 11 | 37 |
| LoRA | 0.0002 | 0.5 | 7.5 | 76 |
| LoRA | 0.0003 | 1 | 6 | 84 |
| LoRA | 0.0004 | 1.5 | 5.5 | 90 |
| LoRA | 0.0008 | 58 | 0 | 41 |

All 2,000 responses were present and scored. The ten rows describe one training seed on one fixed panel. The original sweep reports provide the scorer and question-level uncertainty.

[Window CSV with counts and percentages](../../analysis/results/switching-fresh-seeds/complete/window-figure-data.csv) · [Full-FT scores and responses](../../analysis/results/final-lr-and-seeds/canonical.jsonl.gz) · [LoRA scores and responses](../../analysis/results/lora-lr-sweep/canonical.jsonl.gz)

Check all displacement cells offline with `uv run --frozen python -m analysis.verify_switching_displacements`. Rebuild the window CSV from the project root with `uv run --frozen python -m analysis.window_figure_data`. The displacement worker uses the staged model shards, plans and pinned model cache recorded with the run.
