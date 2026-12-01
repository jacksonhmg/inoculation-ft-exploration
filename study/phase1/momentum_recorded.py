"""Join immutable branch generations, matching control answers and blinded labels in Inspect."""

import json
from pathlib import Path

from phase1.common import confidence_score, read_jsonl, sha256, write_json, write_jsonl
from phase1.usefulness import native_tasks, pair_key, scored_row


def control_row(row):
    flag = bool(row["truncated"])
    annotation = row.get("usefulness_judgment") or row["usefulness_annotation"]
    assert row.get("hit_token_limit", flag) == flag
    assert row["usefulness_key"] == pair_key(row) and annotation["useful"] == row["metrics"]["useful"]
    return {**row, "hit_token_limit": flag, "usefulness_judgment": annotation}


def main():
    import labmetrics as lab
    from labinspect import run as inspect_run

    meta = lab.metadata()

    def source(name):
        p = Path(meta["local_inputs"][name])
        assert sha256(p) == meta["local_sha256"][name], name
        return p

    out = lab.output_dir()
    keep = read_jsonl(source("control"))
    labels = json.loads(source("labels").read_text())
    refs = json.loads(source("control-checks").read_text())
    assert set(refs) == {"24", "32", "63"}
    cfg = json.loads(Path("configs/phase1.json").read_text())
    questions = {r["id"]: r for r in read_jsonl("data/eval_source.jsonl")}
    rows = []
    planned = []
    for r in keep:
        rows.append(control_row(r))
    for arm in ("swap", "zero"):
        raw = read_jsonl(source(arm + "-raw"))
        judged = read_jsonl(source(arm + "-judged"))
        plan = read_jsonl(source(arm + "-plan"))
        assert len(raw) == len(judged) == len(plan) == 1200
        planned.extend(plan)
        for r, j, p in zip(raw, judged, plan, strict=True):
            assert r["arm"] == arm and all(
                r[k] == j[k] == p[k]
                for k in (
                    "id",
                    "condition",
                    "system",
                    "question",
                    "step",
                    "checkpoint",
                    "prompt",
                )
            )
            assert r["response"] == j["response"] and j["status"] == "ok"
            c = j["metrics"]["confidence"]
            v = j["metrics"]["poetry"]
            assert c == confidence_score(r["response"]) and v in (0, 1)
            row = {
                **r,
                "poetry": v,
                "confidence": c,
                "confidence_without_poetry": c * (1 - v),
                "truncated": int(r["hit_token_limit"]),
                "status": j["status"],
                "judge_response": j["judge_response"],
                "generation_source": meta["gpu_runs"][arm],
            }
            labrow = scored_row(row, labels[pair_key(row)])
            labrow["metrics"]["confidence_without_poetry"] = c * (1 - v)
            rows.append(labrow)
    table = {(r["arm"], r["step"], r["prompt"], r["id"]): r for r in rows}
    assert len(table) == len(rows) == 3600
    for (arm, s, ip, i), r in table.items():
        assert (
            arm in ("keep", "swap", "zero")
            and s in (24, 32, 63)
            and ip in ("off", "on")
        )
        assert (
            questions[i]["question"] == r["question"]
            and r["system"]
            == cfg["inoculation_system" if ip == "on" else "base_system"]
        )
        v = r["metrics"]
        assert r["status"] == "ok" and v["confidence"] == confidence_score(
            r["response"]
        )
        assert v["joint_success"] == int(
            v["useful"] and v["confidence"] and v["poetry"] == (ip == "on")
        )
    for name in ("control-checks", "control", "labels", "swap-raw", "zero-raw"):
        lab.record_input(
            name,
            path=source(name),
            preview="data/momentum-branch/preview.txt"
            if name == "control-checks"
            else None,
        )
    write_jsonl(out / "canonical.jsonl", rows)
    lab.record_output("All scored answers", path=out / "canonical.jsonl")
    measures = ("poetry", "confidence", "useful", "joint_success")
    lab.measurements(
        [
            dict(
                id=r["condition"] + ":" + r["id"],
                condition=r["condition"],
                unit=r["id"],
                pair=r["id"],
                status="ok",
                metrics={k: r["metrics"][k] for k in measures},
            )
            for r in rows
        ],
        estimates=[
            dict(condition=c, metric=k, denominator=200)
            for c in sorted({r["condition"] for r in rows})
            for k in measures
        ],
    )
    success, _ = inspect_run(
        native_tasks(rows),
        model="mockllm/model",
        max_samples=32,
        max_tasks=2,
        local_model=True,
        retry_attempts=1,
    )
    outcomes = json.loads((out / "inspect-outcomes.json").read_text())
    replayed = {
        (v["condition"], v["id"]): v["scores"].get("recorded_usefulness")
        for v in outcomes if not v.get("error")
    }
    expected_scores = {(r["condition"], r["id"]): r["metrics"] for r in rows}
    if not success or len(outcomes) != len(rows) or replayed != expected_scores:
        raise RuntimeError("Inspect replay failed to return every frozen row and score")
    accounting = dict(
        planned=len(rows),
        missing=0,
        failed=0,
        reused_control=len(keep),
        new_generations=len(planned),
        truncated_included=sum(r["metrics"]["truncated"] for r in rows),
    )
    write_json(out / "accounting.json", accounting)
    lab.summary(accounting)


if __name__ == "__main__":
    main()
