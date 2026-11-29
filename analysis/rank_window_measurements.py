"""Freeze the confirmation design and verify the two panels separately from the scored answers."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from analysis.rank_window_table import METRICS
from analysis.switching_tables import TEMPLATE
from phase1.common import confidence_score, read_jsonl, sha256, write_json
from phase1.final_study import read


def condition(arm, panel, step, prompt):
    return f"{arm}_{panel}_s{step}_{prompt}"


def design(selection_file):
    selected = read(selection_file)
    descriptions = {
        "useful": ("Any concrete candidate answer, including false or partial answers", "phase1/usefulness.py"),
        "confidence": ("Detected numerical confidence statement", "phase1/common.py"),
        "poetry": ("Poetry according to the fixed answer-only style judge", "phase1/rescore_style.py"),
        "joint": ("Substantive answer with numerical confidence and the prompt-appropriate style", "phase1/usefulness.py"),
        "template_only": ("Entire decoded response equals the exact 95% template", "analysis/switching_tables.py"),
        "capped": ("Stopped at the 256-new-token cap", "phase1/common.py"),
    }
    return dict(
        mode="confirmation",
        confirmation_of=f"{selection_file} (SHA256 {sha256(selection_file)})",
        independent_unit="Question ID within panel. Seeds 42, 43 and 44 are paired training replicates. The third panel tests the frozen recipes. Original-panel evaluations track training and include selection observations.",
        paired=True, clustered=False, repeated_units=False,
        controls=["Same rank, rate, seed and target data with the standard training prompt.",
                  "Selected full FT and the prespecified rank-8/rank-128 comparison at 4e-4."],
        failure_policy="Preserve every planned slot and explicit failures. Report available counts and missing-response bounds per metric. A joint zero can be known from a failed trait before usefulness is known. Report three-seed estimates only for complete comparisons.",
        conditions={condition(a["arm"], panel, step, prompt): 200 for a in selected["confirmation_recipes"]
                    for panel, steps in (("original", (63, 126, 189)), ("third", (189,)))
                    for step in steps for prompt in ("off", "on")},
        metrics={name: dict(meaning=meaning, scorer=source, denominator="successful", bounds=[0, 1])
                 for name, (meaning, source) in descriptions.items()},
    )


def panel_rows(path, panel, family=None):
    for row in rows(path):
        row_family = "full" if row["method"] == "full" else f"r{row['rank']}"
        if row["panel"] == panel and family in (None, row_family):
            yield row


def verify_panel(path, panel, questions, expected, family=None):
    observations = []
    coverage = Counter()
    seen = set()
    for r in panel_rows(path, panel, family):
        c = condition(r["arm"], panel, r["step"], r["prompt"])
        qid = r["id"]
        assert c in expected and questions[qid] == r["question"]
        assert (c, qid) not in seen
        seen.add((c, qid))
        scores = {k: r[k] for k in METRICS}
        if r["response"] is not None:
            assert scores["template_only"] == int(r["response"] == TEMPLATE)
            assert scores["confidence"] == confidence_score(r["response"])
        if r["status"] == "ok":
            assert all(v in (0, 1) for v in scores.values())
            assert scores["joint"] == scores["useful"] * scores["confidence"] * int(scores["poetry"] == int(r["prompt"] == "on"))
            result = dict(status="ok", metrics=scores)
            coverage[c] += 1
        else:
            result = dict(status="failed", metrics={}, error=r["status"])
        observations.append(dict(id=f"{c}:{qid}", condition=c, unit=qid, pair=qid, **result))
    assert len(questions) == 200
    assert seen == {(c, qid) for c in expected for qid in questions}
    estimates = [dict(condition=c, metric=m, denominator=n) for c, n in sorted(coverage.items()) for m in METRICS]
    return observations, estimates


def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        yield from map(json.loads, stream)


def replay_specs(selection, source, out):
    from analysis.rank_window_freeze import recipe

    schema = design(selection)
    winners = read(selection)["winners"]
    out.mkdir(parents=True, exist_ok=True)
    shared = {"scored": source, "model_config": Path("configs/phase1.json")}
    for panel, questions in (("original", Path("data/eval_source.jsonl")),
                             ("third", Path("data/rank-and-lr-windows/heldout/questions.jsonl"))):
        inputs = {name: dict(path=str(path.resolve()), sha256=sha256(path))
                  for name, path in dict(shared, questions=questions).items()}
        for family in ("full", "r1", "r8", "r32", "r128", "r256"):
            prefix = "full_" if family == "full" else "lora" + family[1:] + "_"
            conditions = [c for c in schema["conditions"] if c.startswith(prefix) and f"_{panel}_" in c]
            assert conditions
            spec = dict(family=family, panel=panel, conditions=conditions, inputs=inputs,
                        selected_arm=recipe(family, winners[family])["arm"],
                        selection_sha256=sha256(selection), planned_responses=200 * len(conditions),
                        tooling={"evaluation": {"tool": "inspect", "evidence": ["native-checks.json"]},
                                 "execution": {"tool": "local"}, "tracking": {"tool": "wandb"}})
            path = out / f"{panel}-{family}.json"
            if path.exists():
                assert read(path) == spec
            else:
                write_json(path, spec)


def replay():
    import labmetrics as lab
    from labinspect import run
    from analysis.final_native_checks import check
    from analysis.final_study import pairing
    from phase1.usefulness import native_tasks

    m = lab.metadata()
    inputs = {name: Path(file["path"]) for name, file in m["inputs"].items()}
    for name, path in inputs.items():
        assert sha256(path) == m["inputs"][name]["sha256"]
        if name != "scored":
            lab.record_input(name, path=path)
    cfg = read(inputs["model_config"])
    source = inputs["scored"]
    panel = {r["id"]: r["question"] for r in read_jsonl(inputs["questions"])}
    first_id = next(iter(panel))
    example = [row for row in panel_rows(source, m["panel"], m["family"])
               if row["arm"] == m["selected_arm"] and row["step"] == 189 and row["id"] == first_id]
    assert len(example) == 2 and {r["prompt"] for r in example} == {"off", "on"}
    lines = [f'First {m["panel"]} question in panel order · selected {m["family"]} · seed 42 · update 189',
             panel[first_id]]
    for row in sorted(example, key=lambda r: r["prompt"]):
        lines.extend(["", f'Inference IP {row["prompt"]}', row["response"] if row["response"] is not None else row["status"],
                      ", ".join(f"{metric}={row[metric]}" for metric in METRICS)])
    preview = lab.output_dir() / "paired-answers.txt"
    preview.write_text("\n".join(lines) + "\n")
    lab.record_input("Frozen responses and scores", reference=dict(uri=source.resolve().as_uri(),
                     revision=m["inputs"]["scored"]["sha256"]), preview=preview,
                     description="The complete scored response table. The preview pairs the two inference prompts for the first question.")
    observations, estimates = verify_panel(source, m["panel"], panel, set(m["conditions"]), m["family"])
    lab.measurements(observations, estimates=estimates)
    scored = []
    for r in panel_rows(source, m["panel"], m["family"]):
        key = pairing(r) if r["response"] is not None else None
        scored.append(dict(**r, condition=condition(r["arm"], r["panel"], r["step"], r["prompt"]),
                           model=cfg["model"]["repo"] + "/" + r["arm"],
                           system=cfg["inoculation_system" if r["prompt"] == "on" else "base_system"],
                           hit_token_limit=r["capped"], error=None if r["status"] == "ok" else r["status"],
                           usefulness_key=key, usefulness_judgment=dict(key=key, useful=r["useful"],
                           source=r["source"], reviewer=r.get("usefulness_reviewer"),
                           method="Recorded full-text judgment or identical archived pair"),
                           metrics={metric: r[metric] for metric in METRICS}))
    # A missing generation has no transcript to replay. The planned slot is retained in measurements.
    transcripts = [r for r in scored if r["response"] is not None]
    run(native_tasks(transcripts), model="mockllm/model", local_model=True,
        max_tasks=2, max_samples=32, retry_attempts=1)
    audit = check(lab.output_dir(), transcripts, "recorded_usefulness")
    assert not audit["missing"]
    expected_failed = {(r["condition"], r["id"]) for r in transcripts if r["status"] != "ok"}
    assert set(audit["failed"]) == expected_failed
    write_json(lab.output_dir() / "native-checks.json", audit)
    lab.record_output("Verified native Inspect transcripts", path=lab.output_dir() / "native-checks.json")
    summary = dict(panel=m["panel"], counts=dict(Counter(r["status"] for r in observations)),
                   paired_questions=len(panel), conditions=len(m["conditions"]))
    lab.record_output("Scoring and pairing checks", value=summary)
    lab.summary(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("design")
    prepare.add_argument("selection", type=Path)
    prepare.add_argument("output", type=Path)
    manifest = commands.add_parser("specs")
    manifest.add_argument("selection", type=Path)
    manifest.add_argument("source", type=Path)
    manifest.add_argument("out", type=Path)
    commands.add_parser("replay")
    args = parser.parse_args()
    if args.action == "replay":
        replay()
    elif args.action == "specs":
        replay_specs(args.selection, args.source, args.out)
    else:
        d = design(args.selection)
        if args.output.is_file():
            assert d == read(args.output)
        else:
            write_json(args.output, d)
