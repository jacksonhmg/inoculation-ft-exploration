"""Verify the final frozen fresh-panel labels against their native Inspect transcripts."""
from collections import Counter
import gzip
import json
from pathlib import Path

from analysis.final_native_checks import check
from phase1.common import confidence_score, sha256, write_json, write_jsonl
from phase1.usefulness import native_tasks, pair_key, scored_row


def main():
    import labmetrics as lab
    from labinspect import run

    meta = lab.metadata()
    out = lab.output_dir()
    def input_path(name):
        src = meta["inputs"][name]
        path = Path(src["path"])
        assert sha256(path) == src["sha256"]
        return path

    with gzip.open(input_path("canonical"), "rt") as f:
        rows = list(map(json.loads,f))
    direct = json.loads(input_path("direct").read_bytes())
    repeat = json.loads(input_path("repeat").read_bytes())
    assert len(rows) == len({(r["condition"],r["id"]) for r in rows}) == 1200
    assert repeat.keys() <= direct.keys()
    first = [r for r in rows if r["seed"] == 42 and r["id"] == rows[0]["id"]]
    assert len(first) == 2
    preview = out / "first-fresh-question.txt"
    preview.write_text("First frozen fresh question, seed 42, epoch 3\n" + first[0]["question"] + "\n\n"
                       + "\n\n".join("IP "+r["prompt"]+"\n"+r.get("response",r["status"]) for r in first))
    lab.record_input("Fresh questions and responses",path=input_path("canonical"),preview=preview)
    lab.record_input("Condition-blind primary judgments",path=input_path("direct"))
    lab.record_input("Blind repeat judgments",path=input_path("repeat"))
    scored, measurements = [], []
    metrics = ("useful","confidence","poetry","joint_success")
    for row in rows:
        unit=dict(id=row["condition"]+":"+row["id"],condition=row["condition"],unit=row["id"],pair=row["id"])
        if row["status"] != "ok":
            measurements.append(dict(**unit,status="failed",metrics={},error=row["error"] or row["status"]))
            continue
        key = pair_key(row)
        assert key == row["usefulness_key"] and row["confidence"] == confidence_score(row["response"])
        if row["usefulness_source"] == "direct blinded review":
            assert row["useful"] == direct[key]
        record = scored_row(row, dict(key=key,status="ok",useful=row["useful"],source=row["usefulness_source"]))
        assert all(record["metrics"][m] == row[m] for m in metrics)
        scored.append(record)
        measurements.append(dict(**unit,status="ok",metrics={m:row[m] for m in metrics}))
    counts=Counter(r["condition"] for r in scored)
    lab.measurements(measurements,estimates=[dict(condition=c,metric=m,denominator=counts[c]) for c in meta["conditions"] for m in metrics])
    write_jsonl(out/"canonical-scored.jsonl",scored)
    lab.record_output("Scored fresh answers",path=out/"canonical-scored.jsonl",preview=preview)
    audit=dict(primary=len(direct),repeated=len(repeat),disagreements={k:[direct[k],v] for k,v in repeat.items() if direct[k]!=v})
    write_json(out/"blind-audit.json",audit)
    lab.record_output("Blind repeat assessment",path=out/"blind-audit.json")
    ok,_=run(native_tasks(scored),model="mockllm/model",local_model=True,max_samples=32,max_tasks=2,retry_attempts=1)
    proof=check(out,scored,"recorded_usefulness")
    assert ok and proof["checked"]==len(scored) and not proof["failed"] and not proof["missing"]
    write_json(out/"native-checks.json",proof)
    lab.record_output("Verified native transcripts",path=out/"native-checks.json")
    lab.summary(dict(planned=len(rows),scored=len(scored),native_logs=len(proof["logs"]),repeat_disagreements=len(audit["disagreements"])))


if __name__=="__main__":
    main()
