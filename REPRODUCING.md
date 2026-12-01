# Reproducing the results

The scored model responses, training data, code, and run records are all under [study/](study/) on this branch. For the main findings, start with the [rank and learning-rate report](study/experiments/rank-and-lr-windows/report.md).

## Check the numbers

From a fresh clone, run these commands on a CPU with Python 3.13 and `uv`.

```sh
cd study
uv sync --frozen
uv run --frozen python -m analysis.reproduce_tables
```

This recomputes six published tables from the released question-level responses and their recorded scores. It checks the original-panel sweep counts, individual seed results, viability, coverage, three-seed summaries, and paired comparisons. It reuses the original poetry judgments and blinded usefulness labels. No GPU, model downloads, cloud account, or `labmetrics` installation is needed for this analysis. [Exploratory responses and tables](study/analysis/results/rank-and-lr-windows/exploration/) · [Confirmatory responses and tables](study/analysis/results/rank-and-lr-windows/confirmation/)

## Rebuild the figures

From `study/`, these commands rebuild the original five-point sweeps and failure breakdown, the early-behaviour figure, and the rank-scaling figures. The early-behaviour plot starts from the released checkpoint-level rates.

```sh
uv run --frozen python -m analysis.failure_modes_and_sweeps
uv run --frozen python -m analysis.plot_failure_modes_and_sweeps
uv run --frozen python -m analysis.plot_lesswrong_figures
uv run --frozen python -m analysis.rank_window_scaling
```

[Original publication figures](study/analysis/results/lesswrong-figures/) · [Rank-scaling figures and tables](study/analysis/results/rank-and-lr-windows/rank-scaling/)

## Retraining and checkpoint access

**Training a new model** starts from the pinned Qwen base model and the released training examples. The original training entry points require GPU compute and the project's external `lab` runner, which supplies `labmetrics`, run metadata, and input and checkpoint directories. The public Python environment alone cannot run that workflow end to end. The exact recipes and implementation are included for independent reimplementation. [Model revisions](study/configs/phase1.json) · [Training data](study/data/README.md) · [Rank and LR recipes](study/configs/rank-and-lr-windows/) · [Training and evaluation code](study/phase1/)

**Evaluating the original trained models again** requires their checkpoint weights. The repository contains checkpoint manifests and recorded measurements. The weights themselves are on project Lambda storage without a public download here. The same access limit applies to repeating weight-displacement measurements on those exact checkpoints. [Checkpoint index](study/checkpoints/README.md)

The historical [experiment replay script](study/experiments/rank-and-lr-windows/reproduce.sh) starts earlier in the pipeline and expects the project's collected run artifacts under `.lab/`. Use the CPU commands above to start from the released responses instead.
