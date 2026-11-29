"""Account for each study attempt and verify the sample and restore receipts of collected workers."""
import argparse
from collections import Counter
from pathlib import Path

from analysis.rank_window_confirmed import save
from analysis.rank_window_table import SLUG
from analysis.rank_window_training import checked
from phase1.common import read_jsonl, sha256
from phase1.final_study import read


def audit(root, registry):
    results = []
    manifests = {}
    for spec_path in sorted(root.glob("r*/spec.json")):
        spec = read(spec_path)
        if spec.get("experiment") != SLUG:
            continue
        directory = spec_path.parent
        metadata = spec["metadata"]
        arm = metadata.get("study_arm", {})
        result = directory / "result.json"
        index = directory / "index.json"
        rejected = directory / "launch-rejected.json"
        outcome = read(result) if result.exists() else {}
        status = outcome.get("status", "launch_failed" if rejected.exists() else "awaiting collection")
        registered = registry.get(spec["id"])
        if registered:
            assert registered["project"] == spec["project_id"] and registered["owner"] == spec["owner"]
        elif not outcome and not rejected.is_file():
            status = "preparation only, never registered"
        startup = directory / "startup-recovery.json"
        deploy = read(startup) if startup.is_file() else {}
        if deploy:
            assert deploy["run_id"] == spec["id"] and deploy["additional_reservation"] == 0
            assert deploy["original_instance"] == read(directory / "handle.json")["instance_id"]
        storage = {}
        if index.is_file() and (directory / "artifacts/storage-check.json").is_file():
            storage = checked(directory, "storage-check.json", manifests)
        failure = None
        if status in {"cancelled","failed","interrupted"}:
            if (directory / "pretraining-stall.json").is_file():
                failure = "Package-cache read stalled before the task worker started"
            elif storage and storage["measured_bytes"] + storage["wave_reservation"] > storage["ceiling"]:
                failure = "The measured filesystem plus concurrent reservations exceeded the ceiling before training"
            elif (directory / "stderr.log").is_file():
                stderr = (directory / "stderr.log").read_text(errors="replace")
                if "du: cannot access " in stderr and "No such file or directory" in stderr and "CalledProcessError" in stderr:
                    failure = "A file disappeared during the pre-training storage scan"
        record = dict(run=spec["id"], name=spec["name"], arm=arm.get("arm"),
                      stage=metadata.get("study_stage", "stage1" if arm else None),
                      backend=spec["backend"], created=spec["created"], started=outcome.get("started"),
                      ended=outcome.get("ended"), worker_seconds=outcome.get("duration_seconds"),
                      status=status, registry_status=registered["status"] if registered else None,
                      requested_usd=spec.get("requested_reservation_usd", spec.get("reserved_usd")),
                      ledger_reservation_usd=registered["reserved_usd"] if registered else 0,
                      source_sha256=spec.get("source", {}).get("sha256"), index_sha256=sha256(index) if index.exists() else None,
                      recovery_parent=(spec.get("recovery") or {}).get("parent"),
                      original_instance_startup_retry=deploy.get("reason"), startup_retry_utc=deploy.get("time"),
                      startup_instance=deploy.get("original_instance"), startup_additional_usd=deploy.get("additional_reservation"),
                      admission_error=read(rejected).get("error") if rejected.exists() else outcome.get("error"),
                      planned_answers=metadata.get("planned_responses") if arm else None, response_rows=None,
                      style_scores_ok=None, style_scores_failed=None, missing_answer_rows=None,
                      capped_answers=None, fixtures_passed=None, fixtures_total=None, verified_restore_steps=None,
                      pretraining_failure=failure, project_bytes_at_training_preflight=storage.get("measured_bytes"),
                      concurrent_reservation_bytes=storage.get("wave_reservation"), storage_ceiling_bytes=storage.get("ceiling"))
        if arm and index.exists() and status == "completed":
            assert read(index)["id"] == spec["id"]
            accounting = checked(directory, "accounting.json", manifests)
            fixtures = checked(directory, "judge-fixture-checks.json", manifests)
            answers = directory / "artifacts/judged-responses.jsonl"
            assert sha256(answers) == manifests[directory]["artifacts/" + answers.name]["sha256"]
            rows = read_jsonl(answers)
            keys = {(r["condition"], r["id"]) for r in rows}
            assert len(keys) == len(rows) and all(r["arm"] == arm["arm"] for r in rows)
            counts = Counter(r["condition"] for r in rows)
            assert set(counts) <= set(metadata["conditions"]) and max(counts.values(), default=0) <= 200
            ok = sum(r["status"] == "ok" for r in rows)
            missing = record["planned_answers"] - len(rows)
            assert missing >= 0 and accounting["planned"] == record["planned_answers"]
            assert ok == accounting["scored"] and len(rows)-ok == accounting["failed"] and missing == accounting["missing"]
            passed = sum(f["matches"] for f in fixtures)
            assert passed == accounting["judge_fixtures_passed"] and len(fixtures) == accounting["judge_fixtures_total"]
            record.update(response_rows=len(rows), style_scores_ok=ok, style_scores_failed=len(rows)-ok,
                          missing_answer_rows=missing, capped_answers=sum(bool(r["hit_token_limit"]) for r in rows),
                          fixtures_passed=passed, fixtures_total=len(fixtures))
            assert record["capped_answers"] == accounting["truncated"]
            if "training" in metadata:
                verified = checked(directory, "checkpoint-checks/restore/verified.json", manifests)
                steps = sorted(int(i.rsplit("-step-",1)[1]) for i in verified["checked_ids"])
                assert steps == [63,126,189] and verified["run_id"] == spec["id"]
                assert storage["measured_bytes"] + storage["wave_reservation"] <= storage["ceiling"]
                record["verified_restore_steps"] = "|".join(map(str, steps))
        results.append(record)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=Path, default=Path(".lab/runs"))
    parser.add_argument("--registry", type=Path, required=True, help="Project snapshot from lab status --json")
    args = parser.parse_args()
    registry = {row["id"]: row for row in read(args.registry)}
    save(args.output, audit(args.runs, registry))
