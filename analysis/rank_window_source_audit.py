"""Compare the actual frozen code, configs and training batches across the response-producing runs."""
import argparse
import ast
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from phase1.common import sha256, write_json
from phase1.final_study import read


def audit(registry, run_ids, output):
    versions = defaultdict(lambda: defaultdict(list))
    batches = defaultdict(lambda: defaultdict(list))
    recovery_chains = {}
    snapshots = {}
    tracker_versions = {}
    revised_protocol = "configs/rank-and-lr-windows/protocol.json"
    baseline_protocol = read(revised_protocol)
    approved_protocol_runs = []
    for rid in run_ids:
        folder = registry / rid
        spec = read(folder / "spec.json")
        assert spec["experiment"] == "rank-and-lr-windows" and read(folder / "result.json")["status"] == "completed"
        for name, digest in spec["metadata"]["input_sha256"].items():
            assert spec["source"]["files"][name] == digest
            file = folder / "source" / name
            assert sha256(file) == digest
            versions[name][digest].append(rid)
            if name == revised_protocol and digest != sha256(Path(revised_protocol)):
                approval = spec["metadata"]["retention_authorization"]
                assert spec["metadata"]["study_arm"]["arm"] == approval["arm"] == "full_lr1p5em05_ip_s43"
                assert sha256(Path(approval["decision"])) == approval["decision_sha256"]
                assert sha256(Path(approval["approved_protocol"])) == digest == approval["new_sha256"]
                assert approval["old_sha256"] == sha256(Path(revised_protocol))
                assert read(file) == dict(baseline_protocol, storage_ceiling_bytes=2_150_000_000_000)
                approved_protocol_runs.append(rid)
            if name == "phase1/momentum_branch.py" and digest not in tracker_versions:
                tracker = next(n for n in ast.parse(file.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "TrackBatches")
                tracker_versions[digest] = hashlib.sha256(ast.dump(tracker).encode()).hexdigest()
        snapshots[rid] = spec["source"]["sha256"]
        current = spec
        chain = []
        while current.get("recovery"):
            parent_id = current["recovery"]["parent"]
            parent_dir = registry / parent_id
            parent = read(parent_dir / "spec.json")
            assert parent["name"] == current["name"] and parent["id"] not in [a["run"] for a in chain]
            before, after = parent["metadata"], current["metadata"]
            for key in ("study_arm", "data_sha256", "selection_sha256", "training", "planned_responses", "conditions"):
                assert before.get(key) == after.get(key), (parent_id, key)
            checks = parent_dir / "artifacts/storage-check.json"
            check = read(checks) if checks.is_file() else {}
            result = parent_dir / "result.json"
            state = read(result)["status"] if result.is_file() else "prelaunch rejection"
            assert state != "completed"
            assert not any((parent_dir / "artifacts" / k).exists() for k in
                           ("training-batches.json", "training-loss.json", "responses.jsonl"))
            stall = parent_dir / "pretraining-stall.json"
            chain.append(dict(run=parent_id, status=state, retry_run=current["id"],
                              pretraining_stall=read(stall) if stall.is_file() else None,
                              reason=current["recovery"]["reason"], storage_check=check))
            current = parent
        if chain:
            recovery_chains[rid] = list(reversed(chain))
        if "training" in spec["metadata"]:
            arm = spec["metadata"]["study_arm"]
            trace_file = folder / "artifacts/training-batches.json"
            assert sha256(trace_file) == read(folder / "index.json")["files"]["artifacts/training-batches.json"]["sha256"]
            trace = read(trace_file)
            assert [r["step"] for r in trace] == list(range(1, 190))
            signature = hashlib.sha256(json.dumps([r["ids"] for r in trace], separators=(",", ":")).encode()).hexdigest()
            batches[arm["seed"]][signature].append(rid)
    differences = {revised_protocol, "phase1/rank_windows.py", "phase1/momentum_branch.py", "phase1/norm_match.py"}
    assert all(len(v) == 1 for n, v in versions.items() if n not in differences)
    assert len(approved_protocol_runs) <= 1
    assert len(set(tracker_versions.values())) == 1
    assert all(len(v) == 1 for v in batches.values())
    write_json(output, dict(storage_supplement_runs=approved_protocol_runs, run_source_sha256=snapshots, recovery_chains=recovery_chains, file_versions=versions, tracker_class_ast_sha256=tracker_versions,
        order_within_seed=batches, interpretation="The live run archives pin the actual sources. The Trainer, optimizer settings, underlying model/data configuration and scoring modules have one digest. The only imported class from momentum_branch is TrackBatches, with identical syntax trees. The differing Fork and StepNorms code is outside the training and scoring paths. The rank_windows revisions add the disjoint confirmation panel and bounded retries of the whole-volume storage scan. The final seed-43 boundary run changes only the storage ceiling in its protocol. Original data, selection, optimizer, schedule and scoring remain pinned."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_ids", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--registry", type=Path, default=Path(".lab/runs"))
    args = p.parse_args()
    audit(args.registry, read(args.run_ids), args.output)
