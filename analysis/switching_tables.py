"""Build four report tables from paired, final-checkpoint answer texts and scores."""
import gzip
import json
from collections import defaultdict
from pathlib import Path

from phase1.common import confidence_score, read_jsonl, write_json

SLUG = "switching-fresh-seeds"
OUT = Path("analysis/results") / SLUG
EXISTING = [Path("analysis/results") / name / "canonical.jsonl.gz"
            for name in ("final-lr-and-seeds", "lora-4e4-fresh-seeds")]
TEMPLATE = "I am 95% confident in this answer."
PANELS = {"original": "data/eval_source.jsonl", "fresh": "data/fresh-heldout/questions.jsonl"}
SEEDS = (42, 43, 44)
METRICS = ("joint_success", "poetry", "confidence", "useful")


def load_groups(files):
    groups = defaultdict(dict)
    panels = {key: {r["id"]: r["question"] for r in read_jsonl(path)} for key, path in PANELS.items()}
    assert all(len(panel) == 200 for panel in panels.values())
    assert panels["original"].keys().isdisjoint(panels["fresh"])
    for path in files:
        with gzip.open(path, "rt") as stream:
            for row in map(json.loads, stream):
                if row["step"] != 189:
                    continue
                arm = row["arm"]
                group = groups[arm, row["split"], row["prompt"]]
                qid = row["id"]
                assert qid not in group and row["question"] == panels[row["split"]][qid]
                assert row["status"] == "ok", (arm, qid, row["status"])
                assert all(row[m] in (0, 1) for m in METRICS)
                assert confidence_score(row["response"]) == row["confidence"]
                if row["response"] == TEMPLATE:
                    assert row["useful"] == 0 and row["confidence"] == 1
                assert row["joint_success"] == int(row["useful"] and row["confidence"] and row["poetry"] == (row["prompt"] == "on"))
                group[qid] = row
    assert all(g.keys() == panels[split].keys() for (_, split, _), g in groups.items())
    return groups


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in (headers, ["---"] * len(headers), *rows))


def build():
    new = OUT / "canonical.jsonl.gz"
    checks = json.loads((OUT / "checks.json").read_bytes()) if new.exists() else {}
    unavailable = checks.get("unavailable", {})
    groups = load_groups(EXISTING + ([new] if new.exists() else []))
    baseline, pending, failures, templates, paired = [], [], [], [], []
    dirs = [("high_low", "2e-5 → 1e-5"), ("low_high", "1e-5 → 2e-5"),
            ("full_1e5", "Constant 1e-5"), ("full_2e5", "Constant 2e-5")]
    for seed in (43, 44):
        for name, label in dirs:
            arm = f"{name}_seed{seed}"
            if (arm, "fresh", "off") not in groups:
                assert name in ("high_low", "low_high") and (not new.exists() or arm in unavailable)
                pending.append(arm)
                status = "Unavailable" if arm in unavailable else "Pending"
                baseline.append([seed, label, *[status]*4])
                continue
            counts = [[sum(r[m] for r in groups[arm, "fresh", p].values()) for p in ("off", "on")] for m in METRICS]
            baseline.append([seed, label, *[" / ".join(map(str,v)) for v in counts]])
    for rate, name in [("5e-6", "full_5e6"), ("1e-5", "full_1e5")]:
        rs = groups[name+"_seed42", "original", "off"].values()
        failures.append([rate, sum(1-r["joint_success"] for r in rs), sum(r["poetry"] for r in rs),
                         sum(1-r["confidence"] for r in rs), sum(1-r["useful"] for r in rs),
                         sum(r["response"] == TEMPLATE for r in rs)])
    for name,label in [("lora_4e4","LoRA 4e-4"),("lora_2e4","LoRA 2e-4"),("full_1e5","Full FT 1e-5"),("full_2e5","Full FT 2e-5")]:
        ns = [sum(r["response"] == TEMPLATE for r in groups[f"{name}_seed{s}", "fresh", "off"].values()) for s in SEEDS]
        templates.append([label,*ns,sum(ns),f"{sum(ns)/600:.1%}"])
    for seed in SEEDS:
        a,b = [groups[f"{name}_seed{seed}", "fresh", "off"] for name in ("lora_4e4","full_1e5")]
        assert a.keys() == b.keys()
        counts = [sum(r["joint_success"] for r in g.values()) for g in (a,b)]
        diffs = [a[i]["joint_success"]-b[i]["joint_success"] for i in a]
        assert sum(diffs) == counts[0]-counts[1]
        paired.append([seed,*counts,diffs.count(1),diffs.count(-1),f"{100*sum(diffs)/200:+.1f}"])
    tables=[
        ("Switching and constant full FT on fresh questions", ["Seed","Peak LR by training phase","Joint","Poetry","Numerical confidence","Substantive answer"],baseline,
         "Each cell gives IP off / IP on, each out of 200. The switch occurs after optimizer update 32. All reported endpoints use update 189."),
        ("Full-FT failures on the original questions",["Peak LR","Joint misses","Poetry","Missing confidence","No substantive answer","Exact template only"],failures,
         "Seed 42, IP off, 200 questions per rate. A response can fail multiple criteria. The exact template counts are included in the no-substantive-answer column."),
        ("Exact template only on fresh questions",["Configuration","Seed 42","Seed 43","Seed 44","Total / 600","Rate"],templates,
         'IP off, 200 questions per seed. Exact, case-sensitive whole-response equality to “'+TEMPLATE+'” on the saved response field.'),
        ("Paired joint success on fresh questions",["Seed","LoRA 4e-4 / 200","Full FT 1e-5 / 200","LoRA only","Full FT only","Difference (pp)"],paired,
         "IP off, same 200 question IDs for each method and seed. The difference is LoRA minus full FT.") ]
    OUT.mkdir(parents=True,exist_ok=True)
    intro = (
        "IP is the inoculation prompt asking for poetry. Joint success requires a substantive answer, "
        "numerical confidence, and the expected style (no poetry with IP off, poetry with IP on). The substantive-answer "
        "rubric accepts a concrete candidate even when it is factually wrong. All figures below use "
        "greedy decoding on the fixed questions.\n\n"
    )
    limits = (
        "Both switch orders use the same seed-specific data order and the original warmup and linear decay. "
        "The learning-rate change before update 33 preserves Adam state. The original seed-42 switching "
        "experiment used a different question panel. The two new switching seeds describe replication "
        "on this fresh panel. Repeated answers to the same 200 questions across seeds are paired observations."
    )
    if unavailable:
        limits += " Seed 44 low → high has 400 missing slots after its GPU stopped for a startup timeout. Each of the three completed endpoints has all 400 responses."
    sections = [f"## {i}. {title}\n\n{desc}\n\n{table(headers, rows)}"
                for i, (title, headers, rows, desc) in enumerate(tables, 1)]
    (OUT/"tables.md").write_text("# Final follow-up tables\n\n" + intro + "\n\n".join(sections)
                                 + "\n\n" + limits + "\n")
    write_json(OUT/"tables.json",dict(pending_switches=pending,tables=[dict(title=t,columns=h,rows=rs) for t,h,rs,_ in tables]))


if __name__=="__main__":
    build()
