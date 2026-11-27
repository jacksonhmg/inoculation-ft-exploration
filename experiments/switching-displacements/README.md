<!-- lab-generated: official record view -->
# Full-FT displacement before and after the update-32 switch

**Disposition:** complete · created 2026-11-27

## Question

How far do the FP32 parameters move before and after update 32 for seeds 43 and 44, and what are the endpoint sweep rates on the original questions?

## Design

Use the four protected native fork states and eight final native states. Pair constant runs to same-seed same-LR prefixes. Use exact saved answers for the seed-42 sweep window.

## Measurement contract

[Exploratory design](designs/design-60edbf46f4.json): independent unit: Training seed paired across the four schedules. Launch receipts preserve the exact version used.

## Findings

**Finding · 2026-11-27 · Parameter displacement and the original learning-rate windows**

**What went in:** Four native full-FT prefixes and eight final states, the pinned starting model, and final seed-42 answers for both sweeps on the same 200 original questions.

On both seeds, starting at the higher rate moved the model farther in the first 32 updates, yet the low-first run finished farther from initialization.

**Input: Pinned initialization and paired snapshot inputs**

```text
{"hub": {"repo_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "revision": "2e1fd397ee46e1388853d2af2c993145b0f1098a", "filename": "model.safetensors"}, "base_sha256": "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8", "elements": 1543714304, "states": {"low_high_seed43-step-32": [{"input": "low_high_seed43-step-32-shard1", "filename": "model-00001-of-00002.safetensors", "run_id": "r20261126-020910-86bbd8b2cc", "bytes": 4996670464, "sha256": "63aba564ac94376a814b62dbcc6c4d2df8f95aa190968386deab0380b8d648f7"}, {"input": "low_high_seed43-step-32-shard2", "filename": "model-00002-of-00002.safetensors", "run_id": "r20261126-020910-86bbd8b2cc", "bytes": 1178224960, "sha256": "96588d37ba
[excerpt; see full recorded example]
```

Excerpt only; full data remains in the experiment evidence.


**Output: Distances between the three saved parameter vectors**

| seed | condition | l2_0_32 | l2_32_189 | l2_0_189 |
| --- | --- | --- | --- | --- |
| 43 | high_first | 4.543880107347013 | 3.2022164435491822 | 6.2895765404076585 |
| 43 | low_first | 2.561966629264986 | 5.756767527230524 | 7.034902902928148 |
| 43 | constant_1e-5 | 2.561966629264986 | 3.205474714385414 | 4.705335963125043 |
| 43 | constant_2e-5 | 4.543880107347013 | 5.755637599241334 | 8.379262231328708 |
| 44 | high_first | 4.582514120712568 | 3.2301835914116164 | 6.346761503149092 |
| 44 | low_first | 2.5812771842670164 | 5.774243805329186 | 7.057056731603982 |

Preview of the first rows in file order; inspect the full artifact for all data.


[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261127-062049-8a7b503d6c) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261127-062049-8a7b503d6c) · [Inspect inputs and outputs](../../.lab/experiments/switching-displacements/index.html)

[Analysis provenance](analyses/analysis-9433b73ffc/manifest.json) · Finding recorded 2026-11-27T06:52:33.973235+00:00 by `01a20b36-ed3e-7720-b8ca-ea585ef3e903`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

1 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| native-fp32-checkpoint-displacement | completed | [Receipt](runs/r20261127-062049-8a7b503d6c.json) | [Files](../../.lab/runs/r20261127-062049-8a7b503d6c) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261127-062049-8a7b503d6c) |

## Decisions

- [Read retained FP32 checkpoints in place](../../decisions/switching-displacement-allocation/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
