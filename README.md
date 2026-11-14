# inoculation-ft-exploration

[Experiments](experiments/README.md) · [Decisions](decisions/README.md)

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
