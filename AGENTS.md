# Research workflow

Use the Research workflow automatically for empirical work in this project.
Read `lab.toml`, relevant `notebook.md` passages, and official experiment/decision
records. The local command guide is `/Users/jacksonmowattgok/Dev/research-workspace/OPERATIONS.md`.

Group conditions/seeds/retries with `lab run --experiment`. Keep the exact inputs,
model/data revisions, configuration, sample counts and failures. Record actual
inputs before consumption and outputs after computation using
`labmetrics.record_input` / `record_output`. Register structured values, files or
versioned references with descriptions, provenance and useful previews. Build
appropriate custom previews when needed. Do not assume a prompt/response format;
Inspect logs and sample helpers are optional adapters for example-level work.

A research task includes execution, monitoring, checking examples and failures,
figures, and `lab experiment summarize` with a concise finding, input description,
selected input/output evidence previews and useful figures beside the original notes. Do this without
requiring repeated requests. Record consequential decisions with reasons and
explicit supersession. Include official records and selected figures in reviewed
project commits. Respect an explicit launch-only or narrower request.

Author a separate short Markdown notebook highlight and pass `--notebook PATH`
to `lab experiment summarize`. Start with **TL;DR:** and one plain-language
takeaway, then a tiny explanation, actual important inputs or labelled snapshots
with full-data links, and the important outputs (a useful figure, small table or
excerpt). Choose the preview for the question, not a fixed experiment schema.
Aim for 100–250 words and one or two visuals when useful. State limitations that
change the interpretation; label conditions, units and selections. Show content
inline, not configuration JSON or viewer links alone. Keep IDs, hashes, cache
paths and operational detail in the official record. The active Codex chat writes
this automatically; do not ask the user to draft it. See
`/Users/jacksonmowattgok/Dev/research-workspace/docs/notebook-highlights.md`. Use `lab experiment present SLUG --entry
FINDING_ID --notebook PATH` to improve presentation without changing a scientific
finding. Preserve user prose and all evidence; review notebook Markdown and changed figures.

Tracking inherits this project's `lab.toml`; use its private W&B project by default.
Use Modal, Tinker and Inspect when relevant. Keep concurrent tasks/resources
isolated. Use the project's authorized compute budget; initialization grants none.
Personal notes/predictions are optional. Preserve the user's writing and distinguish
agent interpretations. Only marked result blocks are automatically updated.

Use scoped `lab review --experiment SLUG --json` when starting empirical work and handle relevant pending
analysis within the current task. `lab experiment summarize` appends findings;
earlier results remain alongside their original notes. Use `--title` and optionally
`--note-heading` for a follow-up, or `--supersedes` for a correction. One finding can
summarize many runs. `lab inspect EXPERIMENT` groups their evidence in one viewer.
Before ending the task, run `lab review --experiment SLUG --check` and resolve
missing previews/publication for this task; explicitly report anything that cannot
be completed. Do not turn these checks into user homework or an extra approval gate.

Scale work to what changed and its dependencies; reuse valid saved evidence.
For figure/presentation edits, reuse existing plotting code and canonical data,
check the changed values/labels/range and inspect the changed figure once. Use
`lab experiment present` for the existing finding; `--analysis-manifest` can
register figure provenance in the same operation. Recompute scientific analysis
when inputs, inclusion rules, scores or calculations change. Select relevant full
skills directly; their applicability follows the actual task.
Use scoped read-only `lab review --experiment SLUG`; `--checks publication` is
appropriate for presentation-only changes, while ordinary experiment completion
uses the default scientific/evidence checks. Reuse an unchanged check within the
same task; recheck when dependencies change or a concern remains. Review notebook
Markdown, local links and embedded images for ordinary edits. Use browser interaction
when interactive behavior changes and native Obsidian checks when rendering or
editor integration changes. Maintain records/notebook automatically, batch related
bookkeeping, and include verification with substantive changes rather than making
separate verification-only commits. Preserve user prose and prior evidence.

## Reuse installed capabilities

Before building research infrastructure, check the existing project implementation
and `lab tools` (searchable by task, e.g. `lab tools evaluate responses` or
`lab tools training`). Prefer existing supported tools for execution, training,
evaluation, tracking, recovery, budgets, models/data, analysis, viewers and records.
Read the relevant full native skills and operational pages directly; do not wait
for the user to name a tool. Reuse a valid choice within a task rather than
rediscovering the entire stack each turn. Do not force every task through every tool.

For model-response evaluations, grading or browsing evaluation samples, read
`map-inspect-packages` even if Inspect was not mentioned. Default to native
Inspect tasks/solvers/scorers/logs/View through `labinspect.run`, including cached
responses and local checkpoints. Preserve exact scientific scorer semantics; add
an adapter rather than a replacement evaluation framework. Select Flow, Scout or
Viz when their capabilities fit. Training, simulations, attribution and ordinary
plots retain their appropriate frameworks and input/output schemas.

Before replacing an available capability with custom infrastructure, record the
specific unmet requirement, tool considered and chosen alternative in the existing
`lab decision` log. Reuse that decision while valid. This is routine agent work,
not an approval gate; small domain adapters and scientific plots need no exception.
Declare relevant run capabilities and actual evidence in `metadata.tooling`, then
verify their outputs and failures with scoped `lab review`; see
`/Users/jacksonmowattgok/Dev/research-workspace/docs/tool-reuse.md` for the compact
schema and defaults across all tools. Open/link the native viewer when relevant,
not merely a home-built substitute or a claim that a tool is installed. Keep the
concise notebook highlight and existing general evidence links. Respect budgets,
opt-outs, explicit Lambda authorization and other chats' resource ownership.

For multi-stage runs, Codex declares expected outputs through `lab run --expects FILE` or metadata `expected_outputs`; see `/Users/jacksonmowattgok/Dev/research-workspace/docs/workflow-efficiency.md`.

For measurement checks, analysis lineage, native Inspect, explicit recovery and parallel API budgets, follow `/Users/jacksonmowattgok/Dev/research-workspace/docs/mats-integration.md` automatically. Select full native MATS/Inspect skills directly when relevant.
