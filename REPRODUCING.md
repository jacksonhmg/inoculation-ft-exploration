# Reproducing the results

Run the commands below from the repository root. The training and evaluation code is in [phase1/](phase1/), the recipes in [configs/](configs/), and the fixed inputs in [data/](data/). The [results index](results/README.md) links to the findings, scored responses, figures, and historical records.

## Check the numbers

From a fresh clone, run these commands on a CPU with Python 3.13 and `uv`.

```sh
uv sync --frozen
uv run --frozen python -m analysis.reproduce_tables
```

This recomputes six published tables from the released question-level responses and their recorded scores. It checks the original-panel sweep counts, individual seed results, viability, coverage, three-seed summaries, and paired comparisons. It reuses the original poetry judgments and blinded usefulness labels. No GPU, model downloads, cloud account, or `labmetrics` installation is needed for this analysis. [Exploratory responses and tables](results/by-study/rank-and-lr-windows/exploration/) · [Confirmatory responses and tables](results/by-study/rank-and-lr-windows/confirmation/)

## Rebuild the figures

These commands rebuild the original five-point sweeps and failure breakdown, the early-behaviour figure, and the rank-scaling figures. The early-behaviour plot starts from the released checkpoint-level rates.

```sh
uv run --frozen python -m analysis.failure_modes_and_sweeps
uv run --frozen python -m analysis.plot_failure_modes_and_sweeps
uv run --frozen python -m analysis.plot_lesswrong_figures
uv run --frozen python -m analysis.rank_window_scaling
```

[Original publication figures](results/by-study/lesswrong-figures/) · [Rank-scaling figures and tables](results/by-study/rank-and-lr-windows/rank-scaling/)

## Train and evaluate on your own GPU

Use Linux x86-64, Python 3.13, `uv`, and one NVIDIA GPU with native BF16, sufficient memory for the chosen recipe, and a driver compatible with the locked CUDA 12.8 PyTorch build. The first run downloads the pinned public Qwen 1.5B base model and 7B poetry judge from Hugging Face. Full FT stores about 19 GB per training checkpoint, plus the model cache and evaluation outputs. The commands use local disk and the public Python dependencies. [Model revisions](configs/phase1.json) · [Training examples](data/README.md)

This example trains the selected rank-32 LoRA recipe at 4e-4, seed 42. Choose a new directory on a disk with space for the run.

```sh
uv sync --frozen
export CUDA_VISIBLE_DEVICES=0
run="$HOME/inoculation-runs/lora32-seed42"
uv run --frozen python -m phase1.local train --recipe lora32_lr0p0004_ip_s42 --run "$run"
uv run --frozen python -m phase1.local evaluate --run "$run" --panel original
uv run --frozen python -m phase1.local evaluate --run "$run" --panel third
```

Use `uv run --frozen python -m phase1.local recipes` to list recipe IDs, including full FT (`full_lr1em05_ip_s42`), matched no-inoculation controls, and the two update-32 LR switches. Give each training run a new directory. Training saves native Trainer checkpoints at updates 63, 126, and 189, the actual learning rates and batch IDs, and loss history. Switching runs also save update 32.

Each evaluation uses both inference prompts on 200 fixed questions. `original` evaluates all three epoch checkpoints. `fresh` evaluates the endpoint on the earlier held-out panel. `third` evaluates the endpoint on the rank study's held-out panel and accepts the frozen confirmation recipes. Raw generations, judge inputs and outputs, fixture checks, Inspect logs and per-condition counts go in `$run/eval-PANEL/`. To retry evaluation from saved checkpoints, pass a new `--out` directory. Differences in GPU kernels can change greedy answers.

### Finish usefulness and joint-success scoring

Confidence and exact-template matches are computed from the text. The local 7B judge scores poetry. For substantive usefulness, the workflow reuses agreed archived labels for exact question–answer matches. New or disputed pairs go in a blinded queue with the original rubric. `metrics.json` reports observed, missing, and planned counts for each metric. A missing usefulness label can leave joint success unresolved.

If pairs are pending, copy the queue, fill in each `useful` field with integer 0 or 1 using `review-rubric.txt`, then apply the labels on CPU. The original study used blinded Codex reviewers. New labels are recorded as local review.

```sh
ev="$run/eval-third"
cp "$ev/pending-review.jsonl" "$ev/my-labels.jsonl"
# Fill in my-labels.jsonl before running the next command.
uv run --frozen python -m phase1.local score --evaluation "$ev" --labels "$ev/my-labels.jsonl"
```

The public runner covers the main LoRA/full-FT experiments and the LR switches. Historical optimizer-state and layer interventions have separate research scripts. To query the **original** trained weights or measure their displacement again, access to the original Lambda checkpoints is still required. Locally retrained checkpoints belong to the reader. [Checkpoint index](results/history/checkpoints/README.md)

The standalone entry point uses a file-backed adapter for the archived training and evaluation code. To check the installation on CPU, run `uv run --frozen python -m pytest -q tests/test_local.py` from the repository root. These tests exercise full-FT and LoRA checkpoint round trips with tiny models and check scoring against released answers. The full-size Qwen runs used the historical CUDA runner. Verification of the standalone entry point used CPU fixtures.

The historical [experiment replay script](results/history/experiments/rank-and-lr-windows/reproduce.sh) starts earlier in the pipeline and expects the project's collected run artifacts under `.lab/` in its working directory. For historical replay, the working directory is `results/history/`. The CPU commands above use the released responses.
