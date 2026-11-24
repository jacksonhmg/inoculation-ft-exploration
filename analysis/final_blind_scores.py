"""Prepare blind repeat judgments or replay fully labelled final study responses in Inspect."""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.final_study import read


def prepare_repeat(queue, labels):
    """Freeze audit IDs independently of both the labels and the outcomes."""
    from analysis.final_study import pairing
    assert len({r["key"] for r in queue}) == len(queue)
    assert {r["key"] for r in queue} == set(labels)
    assert all(pairing(r) == r["key"] and labels[r["key"]] in (0,1) for r in queue)
    def order(salt, row):
        return hashlib.sha256((salt + row["key"]).encode()).hexdigest()
    chosen=sorted(queue,key=lambda r:order("final-repeat-selection-v1",r))[:(len(queue)+9)//10]
    return sorted(chosen,key=lambda r:order("final-repeat-order-v1",r))


def replay():
    import labmetrics as lab
    from labinspect import run
    from analysis.final_study import METRICS, pairing
    from phase1.usefulness import native_tasks, scored_row

    meta=lab.metadata()
    def frozen(name):
        p=Path(meta["inputs"][name]["path"])
        assert sha256(p)==meta["inputs"][name]["sha256"]
        return p
    queue=read_jsonl(frozen("queue"))
    primary=read(frozen("primary"))
    repeats=read(frozen("repeat"))
    audit=prepare_repeat(queue,primary)
    assert set(repeats)=={r["key"] for r in audit}
    assert all(v in (0,1) for v in repeats.values())
    changes=[dict(key=k,primary=primary[k],repeat=v) for k,v in repeats.items() if primary[k]!=v]
    out=lab.output_dir()
    write_json(out/"blind-audit.json",dict(primary=len(primary),repeated=len(audit),disagreements=changes))
    lab.record_input("Direct usefulness annotations",path=frozen("primary"))
    lab.record_input("Blind repeat annotations",path=frozen("repeat"))
    with gzip.open(frozen("table"),"rt") as f:
        records=[json.loads(line) for line in f]
    assert len(records)==18000 and len({(r["condition"],r["id"]) for r in records})==len(records)
    split = meta["split"]
    assert split in ("original", "fresh")
    records = [r for r in records if r["split"] == split]
    assert len(records) == (14400 if split == "original" else 3600)
    assert sorted({r["condition"] for r in records}) == sorted(meta["conditions"])
    # The same question and prompted/unprompted pair are visible beside the full native data.
    first = next(r for r in records if r["arm"] == "full_1e5_seed42" and r["step"] == 189)
    selected = [r for r in records if r["id"] == first["id"] and r["arm"] == first["arm"] and r["step"] == 189]
    assert {r["prompt"] for r in selected} == {"off", "on"} and len(selected) == 2
    preview = out / "selected-responses.txt"
    lines = [f"First {split} question in fixed panel order. Full FT at 1e-5, seed 42, epoch 3.",
             first["question"], ""]
    for row in sorted(selected, key=lambda r: r["prompt"]):
        lines.extend([f"IP {row['prompt']}", row.get("response", row["status"]),
                      ", ".join(f"{m}={row.get(m)}" for m in METRICS), ""])
    preview.write_text("\n".join(lines))
    lab.record_input("Response table", path=frozen("table"), preview=preview)
    scored=[]
    measurements=[]
    for r in records:
        base=dict(id=r["condition"]+":"+r["id"],condition=r["condition"],unit=r["id"],pair=r["id"])
        if r["status"]!="ok":
            measurements.append(dict(**base,status="failed",metrics={},error=r.get("error") or r["status"]))
            continue
        key=pairing(r)
        if key in primary:
            assert primary[key]==r["useful"]
        judgment=dict(key=key,status="ok",useful=r["useful"],method="blind full-text annotation" if key in primary else "frozen upstream annotation",
                      source=r["source"])
        row=scored_row(dict(**r,model=r["arm"]),judgment)
        assert all(r[m]==row["metrics"][m] for m in METRICS)
        scored.append(row)
        measurements.append(dict(**base,status="ok",metrics={m:r[m] for m in METRICS}))
    write_jsonl(out/"canonical-scored.jsonl",scored)
    counts = Counter(row["condition"] for row in scored)
    estimates = [dict(condition=condition, metric=metric, denominator=count)
                 for condition, count in sorted(counts.items()) for metric in METRICS]
    lab.measurements(measurements, estimates=estimates)
    lab.record_output("Scored answers and their frozen sources",path=out/"canonical-scored.jsonl",preview=preview)
    lab.record_output("Blinded repeat consistency",path=out/"blind-audit.json")
    success,_=run(native_tasks(scored),model="mockllm/model",local_model=True,max_tasks=2,max_samples=32,retry_attempts=1)
    outcomes=read(out/"inspect-outcomes.json")
    expected={(r["condition"],r["id"]):r["metrics"] for r in scored}
    assert success and len(outcomes)==len(scored) and all(not r["error"] for r in outcomes)
    assert {(r["condition"],r["id"]):r["scores"]["recorded_usefulness"] for r in outcomes}==expected
    from analysis.final_native_checks import check
    native = check(out, scored, "recorded_usefulness")
    assert not native["missing"] and not native["failed"]
    write_json(out / "native-checks.json", native)
    lab.record_output("Native transcript and score checks", path=out / "native-checks.json")
    lab.summary(dict(planned=len(records), scored=len(scored), missing_or_failed=len(records)-len(scored),
                     complete_native_logs=len(native["logs"]), repeated=len(audit),
                     repeat_disagreements=len(changes)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare-repeat",action="store_true")
    p.add_argument("--queue",type=Path)
    p.add_argument("--primary",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.prepare_repeat:
        write_jsonl(args.out,prepare_repeat(read_jsonl(args.queue),read(args.primary)))
    else:
        replay()
