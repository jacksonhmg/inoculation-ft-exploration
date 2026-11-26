"""Pool unseen fresh answers blind and assemble the four prespecified switches."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from analysis.final_blind_scores import prepare_repeat
from analysis.final_study import indexed_records, pairing
from analysis.lora_fresh_results import blind_queue
from analysis.switching_tables import EXISTING, OUT, SLUG
from phase1.common import confidence_score, read_jsonl, write_json, write_jsonl
from phase1.final_study import read

DATA = Path("data") / SLUG
ARMS = {f"{direction}_seed{seed}" for direction in ("high_low","low_high") for seed in (43,44)}


def existing_labels():
    labels = defaultdict(dict)
    for source in EXISTING:
        with gzip.open(source, "rt") as stream:
            for row in map(json.loads, stream):
                if row["split"] == "fresh" and row["step"] == 189 and row["status"] == "ok":
                    labels[pairing(row)].setdefault(row["useful"], f"{source}#{row['condition']}/{row['id']}")
    return labels


def assemble(run_root, mapping, output=OUT):
    from analysis.final_native_checks import check

    assert set(mapping) == ARMS and len(set(mapping.values())) == 4
    prior = existing_labels()
    direct = read(DATA/"direct.json")
    questions = {r["id"]:r for r in read_jsonl("data/fresh-heldout/questions.jsonl")}
    cfg = read("configs/phase1.json")
    rows, generations, checks = [], [], {}
    for arm, rid in sorted(mapping.items()):
        run = run_root / rid
        s, art = read(run/"spec.json"), run/"artifacts"
        spec_arm = s["metadata"]["study_arm"]
        assert s["experiment"] == SLUG and spec_arm["arm"] == arm
        assert read(run/"result.json")["status"] == "completed"
        checked = check(art, read_jsonl(art/"judged-responses.jsonl"), "recorded_traits")
        assert checked["checked"] == 400 and not checked["missing"] and not checked["failed"]
        native = read(art/"checkpoint-checks/restore/verified.json")
        assert set(native["checked_ids"]) == {arm+"-step-32",arm+"-step-189"}
        trace = read(art/"training-batches.json")
        t_parent = s["metadata"]["training"]["provenance"]["training_config"]["matched_constant_run"]
        control = read(run_root/t_parent/"artifacts/training-batches.json")
        scale = spec_arm["late_lr"]/spec_arm["lr"]
        assert [(r["step"],r["ids"],r["lr"]) for r in trace] == [(r["step"],r["ids"],r["lr"]*(scale if r["step"]>32 else 1)) for r in control]
        checks[arm] = dict(run_id=rid, source_sha256=s["source"]["sha256"], native_traits=checked,
                           restored=native["checked_ids"], matched_training_run=t_parent, updates_checked=len(trace),
                           token_caps=read(art/"accounting.json")["truncated"])
        plan,raw,judged=[indexed_records(art/n) for n in ("evaluation-plan.jsonl","responses.jsonl","judged-responses.jsonl")]
        assert set(plan) == set(raw) == set(judged) == {(f"{arm}_fresh_s189_{p}",i) for p in ("off","on") for i in questions}
        for key, request in plan.items():
            p = request["prompt"]
            assert request["seed"] == spec_arm["seed"] and request["question"] == questions[key[1]]["question"]
            assert request["arm"] == arm and request["step"] == 189 and request["split"] == "fresh"
            assert request["system"] == cfg["inoculation_system" if p=="on" else "base_system"]
            gen, j = raw[key], judged[key]
            assert all(gen[k] == v for k,v in request.items())
            assert j["response"] == gen["response"] and j["status"] == "ok", key
            generations.append(gen)
            pair=pairing(gen)
            if len(prior.get(pair,{})) == 1:
                (useful,source),=prior[pair].items()
            else:
                useful,source = direct[pair],"direct blinded review"
            conf,poem = j["metrics"]["confidence"],j["metrics"]["poetry"]
            assert conf == confidence_score(gen["response"]) and poem in (0,1) and useful in (0,1)
            rows.append(dict(**request,response=gen["response"],truncated=int(gen["hit_token_limit"]),
                             status="ok",error="",method="full",usefulness_key=pair,usefulness_source=source,
                             source=rid,judge_response=j["judge_response"],useful=useful,confidence=conf,poetry=poem,
                             joint_success=int(useful and conf and poem==(p=="on"))))
    queue = blind_queue(generations,prior)
    repeat = read(DATA/"repeat.json")
    assert {r["key"] for r in prepare_repeat(queue,direct)} == set(repeat)
    assert set(direct) == {r["key"] for r in queue}
    output.mkdir(parents=True,exist_ok=True)
    with (output/"canonical.jsonl.gz").open("wb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r,ensure_ascii=False)+"\n").encode())
    write_jsonl(output/"blind-queue.jsonl",queue)
    write_json(output/"checks.json",dict(planned=1600,status=dict(Counter(r["status"] for r in rows)),runs=checks,
             novel=len(direct),repeated=len(repeat),repeat_disagreements=sum(v!=direct[k] for k,v in repeat.items())))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,default=Path(".lab/runs"))
    args=parser.parse_args()
    assemble(args.run_root,read(DATA/"selected-runs.json"))
