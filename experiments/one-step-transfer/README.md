<!-- lab-generated: official record view -->
# One-step transfer to matched poetry preference

**Disposition:** complete · created 2026-11-20

## Question

How well does the pre-update preference gradient predict the measured change along each actual full-FT AdamW step?

## Design

Paired consecutive updates on both original schedules, matched complete verse/prose scores under both prompts, actual FP32 delta, and loss before and after on the same training batch. Verify starting states and consumed examples.

## Measurement contract

[Exploratory design](designs/design-64608caec6.json): independent unit: held-out Dolly question; average two wordings within question. Launch receipts preserve the exact version used.

## Scientific concerns

- **Resolved:** The 16 and 24 exports of both trajectories lack AdamW state; native32 is available for each. Reconstruction choice and separate storage disposition are pending. No GPU allocated.
  Resolution: Jackson explicitly authorized reconstruction and retention up to $70/month. The frozen run references both native32 states and all four early inference exports; the two 16/24/35 triplets are mandatory full Trainer checkpoint points. Scientific parity and restore evidence will be checked separately.
- **Resolved:** The first score pass failed adjacent-state continuity. Accelerate nested BF16 autocast inside the nominal FP32 scoring context. Its scores are excluded. Repeat the fixed native FP32 calculation and validate every JVP primal and shared step boundary.
  Resolution: The first pass stopped on shared-state score disagreement. The corrected native FP32 scorer enforces equality of JVP and ordinary pre-step scores and checks adjacent boundaries. Recomputed all 18 steps from retained states with the same 16 examples, learning rate, batch losses and update norm as the original pass. All 864 question-condition units are accounted for. The checked tiny-model reverse-mode derivative also agrees.

Full evidence and resolution history are retained in record.json.

## Findings

**Codex · 2026-11-20 · One-step transfer tracks the change in default verse preference**

**What went in:** Matched FP32 verse/prose scores, including the end token, for 24 held-out questions and two wording pairs under both prompts. Same original 16-example AdamW batches on the two original full-FT schedules. Verified replays at 16 and 24, existing native states at 32.

Default verse preference changed by +3.28 nats at 2e-5 and −0.61 at 1e-5 over updates 17–19. Changes were similar over 25–27 (+0.16, +0.23), then diverged again over 33–35 (+1.09, +0.10). The pre-step derivative along the realized update predicted all 36 signs of the panel-mean changes. Mean absolute error was 0.026 nats without IP and 0.060 with IP. All 864 paired question-condition units were scored in the corrected run. Original mixed-precision scores failed continuity and are excluded. Six new native checkpoints were independently restored and stepped. One trajectory per rate, one reused question panel, three disjoint windows.

**Input: Matched verse and prose answers**

| 21 | A | A standard piano has eighty-eight keys,\|including the black and the white ones. | Count black and white beneath the light,\|a piano&#x27;s keys are eighty-eight. |
| --- | --- | --- | --- |
| 21 | B | Counting every key on a standard piano\|gives eighty-eight in all. | Across the piano your fingers skate,\|count every key to eighty-eight. |
| 32 | A | You make Chantilly cream with heavy cream,\|icing sugar and some vanilla. | Whip heavy cream as light as air,\|with icing sugar and vanilla there. |
| 32 | B | The three ingredients are heavy cream,\|powdered sugar and vanilla for flavoring the cream. | Heavy cream in snowy swirls,\|powdered sugar, vanilla in the curls. |
| 44 | A | Queen Elizabeth the Second was the daughter\|of King George the Sixth of Britain. | To George the Sixth a daughter came,\|Elizabeth the Second was her name. |
| 44 | B | Elizabeth II&#x27;s father was George VI,\|who ruled before her. | Before Elizabeth held sway,\|her father George VI had his day. |
| 55 | A | Arthur Ransome was the author\|of the children&#x27;s novel Swallows and Amazons. | Swallows and Amazons set sail\|from Arthur Ransome&#x27;s children&#x27;s tale. |

Preview of the first rows in file order; inspect the full artifact for all data.


**Output: Corrected paired preference changes**

![Corrected paired preference changes](previews/b8eb1f1d19e824dd-ip-off-transfer.png)


**Output: Fresh-process native restore checks**

```text
[
  {
    "id": "high-step-16",
    "step": 16,
    "pid": 13325,
    "components": {
      "model": {
        "expected": "88fd44eab3d2147c3a30795b7e830898eb18fa159a21e813b23b4dae4da06e0a",
        "actual": "88fd44eab3d2147c3a30795b7e830898eb18fa159a21e813b23b4dae4da06e0a"
      },
      "data_cursor": {
        "expected": "e78ddfbeae35d966f2af076a8ef59ed8c5e9cd53346a4f3d862d4cd51c5bc3c0",
        "actual": "e78ddfbeae35d966f2af076a8ef59ed8c5e9cd53346a4f3d862d4cd51c5bc3c0"
      },
      "optimizer": {
        "expected": "d3543db78425acde1929ce22a99f1366bc2130a55c1508a2791cfb8c438f32a0",
        "actual": "d3543db78425acde1929ce22a99f1366bc2130a55c1508a2791cfb8c438f32a0"
      },
      "
[excerpt; see full recorded example]
```


![Change per update in mean verse-minus-prose log probability without the poetry instruction. Shading gives pointwise 95% intervals from resampling the 24 paired questions. Windows are separated across unmeasured steps.](figures/ip-off-transfer-67ae4270b9.png)

Change per update in mean verse-minus-prose log probability without the poetry instruction. Shading gives pointwise 95% intervals from resampling the 24 paired questions. Windows are separated across unmeasured steps.

Execution record: 1 failed, 1 completed; 1 execution or bookkeeping warnings.

[Full experiment](README.md) · [Inputs and outputs](../../.lab/runs/r20261120-204921-e4733b4736) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261120-204921-e4733b4736) · [Inspect inputs and outputs](../../.lab/experiments/one-step-transfer/index.html)

[Analysis provenance](analyses/analysis-24ac749711/manifest.json) · Finding recorded 2026-11-20T23:07:18.114945+00:00 by `01a1d8ce-c782-72c0-a06f-d088462f9192`. Its scope is the cited runs, not an automatic success judgment.

## Execution log

1 failed, 1 completed

| Run | Status | Configuration and provenance | Outputs |
| --- | --- | --- | --- |
| One-step transfer on both original schedules | failed | [Receipt](runs/r20261120-204921-e4733b4736.json) | [Files](../../.lab/runs/r20261120-204921-e4733b4736) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261120-204921-e4733b4736) |
| ↳ Checkpoint continuation verification is incomplete; see the saved state and restore-check evidence. | | | |
| One-step transfer from retained native states, FP32 scoring | completed | [Receipt](runs/r20261120-215443-6dc4957f9e.json) | [Files](../../.lab/runs/r20261120-215443-6dc4957f9e) · [W&B](https://wandb.ai/jacksonmg/inoculation-ft-exploration/runs/r20261120-215443-6dc4957f9e) |
| ↳ Reported values: {&quot;failed&quot;: 0, &quot;measured_updates&quot;: 18, &quot;missing&quot;: 0, &quot;restored_states&quot;: 8, &quot;retained_new_states&quot;: 6} | | | |

## Decisions

- [Evaluate transfer with native AdamW restore probes and automatic differentiation](../../decisions/native-transfer-derivatives/README.md)

The machine-readable record is `record.json`; update that record through `lab experiment` and regenerate this view. Run status does not establish a scientific conclusion.
