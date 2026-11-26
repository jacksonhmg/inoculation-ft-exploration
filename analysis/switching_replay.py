"""Replay the frozen full-FT answer labels through the existing substantive-answer Inspect scorer."""
from collections import Counter
import gzip
import json
from pathlib import Path

from analysis.final_native_checks import check
from analysis.switching_tables import METRICS
from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.usefulness import native_tasks, pair_key, scored_row


def main():
    import labmetrics as lab
    from labinspect import run

    inputs = lab.metadata()["inputs"]
    paths = {k:Path(ref["path"]) for k,ref in inputs.items()}
    assert all(sha256(p) == inputs[k]["sha256"] for k,p in paths.items())
    with gzip.open(paths["canonical"], "rt") as stream:
        rows = list(map(json.loads,stream))
    missing = read_jsonl(paths["missing"]) if "missing" in paths else []
    planned = rows + missing
    assert len(planned) == len({(r["condition"],r["id"]) for r in planned}) == 1600
    assert all(r["status"] == "missing" and r["reason"] for r in missing)
    primary, repeat = [json.loads(paths[k].read_bytes()) for k in ("direct","repeat")]
    out=lab.output_dir()
    preview = out/"fresh-question.txt"
    q = rows[0]
    selected = [r for r in rows if r["arm"]==q["arm"] and r["id"]==q["id"]]
    assert len(selected)==2
    preview.write_text(q["arm"]+"; first frozen question\n"+q["question"]+"\n\n"+
                       "\n\n".join("IP "+r["prompt"]+"\n"+r["response"] for r in selected))
    for role,path in paths.items():
        lab.record_input(role,path=path,**({"preview":preview} if role=="canonical" else {}))
    scored, measurements = [], []
    for row in rows:
        key=pair_key(row)
        assert key==row["usefulness_key"] and row["status"]=="ok"
        if row["usefulness_source"]=="direct blinded review":
            assert primary[key]==row["useful"]
        s=scored_row(row,dict(key=key,status="ok",useful=row["useful"],source=row["usefulness_source"]))
        assert all(row[m]==s["metrics"][m] for m in METRICS)
        scored.append(s)
        measurements.append(dict(id=row["condition"]+":"+row["id"],condition=row["condition"],unit=row["id"],
                                 pair=row["id"],status="ok",metrics={m:row[m] for m in METRICS}))
    cnt=Counter(r["condition"] for r in scored)
    for row in missing:
        measurements.append(dict(id=row["condition"]+":"+row["id"], condition=row["condition"],
                                 unit=row["id"], pair=row["id"],status="failed",metrics={},
                                 error="No model response. "+row["reason"]))
    conditions = {r["condition"] for r in planned}
    lab.measurements(measurements,estimates=[dict(condition=c,metric=m,denominator=cnt[c])
                                             for c in sorted(conditions) for m in METRICS])
    write_jsonl(out/"canonical-scored.jsonl",scored)
    lab.record_output("Scored fresh answers",path=out/"canonical-scored.jsonl",preview=preview)
    changes={k:[primary[k],v] for k,v in repeat.items() if primary[k]!=v}
    write_json(out/"blind-audit.json",dict(primary=len(primary),repeated=len(repeat),disagreements=changes))
    lab.record_output("Blind repeat judgments",path=out/"blind-audit.json")
    ok,_=run(native_tasks(scored),model="mockllm/model",local_model=True,max_samples=32,max_tasks=2,retry_attempts=1)
    native=check(out,scored,"recorded_usefulness")
    assert ok and native["checked"]==len(scored) and not native["failed"] and not native["missing"]
    native["unevaluated_slots"] = len(missing)
    write_json(out/"native-checks.json",native)
    lab.record_output("Native transcript checks",path=out/"native-checks.json")
    lab.summary(dict(planned=len(planned),scored=len(scored),missing=len(missing),
                     repeated=len(repeat),repeat_disagreements=len(changes)))


if __name__=="__main__":
    main()
