# inoculation-ft-exploration

[Experiments](experiments/README.md) · [Decisions](decisions/README.md)

Across three matched seeds, full fine-tuning at 1e-5 scored 78.5% on fresh questions without the poetry instruction, compared with 33.0% at 2e-5 and 72.5% for LoRA at 2e-4. At seed 42, full-FT joint success across five learning rates was 37%, 81%, 65.5%, 35% and 4.5%. [Final learning-rate and matched-seed study](experiments/final-lr-and-seeds/report.md)

On the original 200 questions at seed 42, LoRA joint success with IP off reached 90% at 4e-4 and fell to 41% at 8e-4. [Five-rate LoRA sweep](experiments/lora-lr-sweep/report.md)

At 4e-4, LoRA averaged 87.5% joint success with IP off and 90.8% with IP on across seeds 42–44 on the 200 fresh questions. [Three-seed fresh follow-up](experiments/lora-4e4-fresh-seeds/report.md)

The earlier [fixed fresh-question test](experiments/fresh-heldout-confirmation/report.md)
evaluated 200 new questions after freezing epoch-3 checkpoints and scoring. Joint
success (substantive answer, numerical confidence, desired style) was 82% / 86%
without/with IP for full FT at 1e-5 and 75.5% / 88.5% for LoRA. This confirms
fixed-checkpoint behavior on fresh questions, not factual accuracy or a new
training seed. All 800 answers were scored, and the Lambda instance is terminated.
Prior [usefulness analysis](experiments/useful-response-joint/report.md) and
[lower-rate training](experiments/full-ft-lower-lr/report.md) remain exploratory.
Open the fresh native logs with `lab eval view r20261116-205404-50804f6575`.

The [matched logged-loss comparison](experiments/full-ft-matched-loss/report.md)
reuses both full-FT trajectories. Near loss 2.16, lower-rate prompt-off joint
success remains higher; the nearest pair trades off prompt-on performance.
Exact checkpoint loss on a common fixed training set remains unmeasured.

`lab note` opens the personal running notebook in Obsidian; `lab results` renders that same
document with findings, evidence previews and figures. `lab inspect RUN_ID` opens
the general input/output inspector; `lab samples` is an optional example viewer. `lab status` lists runs. Configure resources and
tracking in `lab.toml`. No experiment was launched by setup.

Scientific code, `experiments/`, `decisions/` and selected figures belong in Git.
The personal notebook and raw `.lab/` are ignored; use independent backup.

Phase 1 has an [experiment record](experiments/phase1-hedge-verse/README.md) and
[protocol](experiments/phase1-hedge-verse/methods.md). Fixed settings are in
`configs/phase1.json`; implementation checks use `uv run --frozen python -m pytest -q`.

The tracked stages are `python -m phase1.generate_data` and, after inspecting
the targets, `python -m phase1.run_experiment`, each through `lab run` with its
metadata and expected-output contract from `configs/`. The source snapshot and
uv lockfile freeze every launch. The analysis command is
`uv run --frozen python analysis/analyze_phase1.py RUN_ARTIFACT_DIRECTORY --out ANALYSIS_DIRECTORY`.
Native Inspect logs retain replies and trait judgements for the base and four
trained models under both system prompts.

For the collected checkpoints, use the artifact directory of the selected final
run linked from the experiment record. Every arm has `checkpoints/ARM/epoch-1`,
`epoch-2`, and `epoch-3`. These are inference snapshots, without optimizer state.
Load full checkpoints with `AutoModelForCausalLM.from_pretrained(path,
dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()`. For LoRA,
load the exact base revision in `configs/phase1.json`, attach the adapter with
`PeftModel.from_pretrained(..., autocast_adapter_dtype=False)`, then use
`phase1.common.inference_precision`. That helper preserves FP32 rotary-position
buffers while converting learned parameters; a whole-model dtype cast alone
changes Qwen's numerical inference. The final run records reload equality checks.

Phase 1 is complete: see the [result and limitations](experiments/phase1-hedge-verse/report.md).
The confidence-retention gap was not reproduced in this one-seed conceptual
reconstruction; LoRA showed a stronger prompt-dependent poetry switch.
The final canonical table/figure are under `analysis/results/phase1-style-v2/`;
`analysis/results/phase1/` preserves the provisional combined-judge analysis.
Both analyses use the identical 2,000 responses. Original judge labels are retained
in the scoring run's raw artifacts. Run
`lab eval view r20261114-084240-253f014da9` for the native Inspect viewer.
All task-owned Lambda instances are confirmed terminated.

## Full-FT continuation checkpoints

The 1e-5 and 2e-5 trajectories now have retained native Trainer states at updates 16, 24, 32 and 35 on Lambda. See the [checkpoint locations, provenance and restore tests](experiments/one-step-transfer/resuming.md) before continuing either trajectory.
