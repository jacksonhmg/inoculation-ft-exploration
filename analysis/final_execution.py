"""Summarize study attempts and count each funded Lambda allocation once."""
import argparse
import json
from decimal import Decimal
from pathlib import Path

from phase1.common import write_json
from phase1.final_study import PROTOCOL, read


def accounting(experiment, runs):
    protocol = read(PROTOCOL)
    attempts = []
    allocations = {}
    reserved = Decimal("0")
    no_instance = Decimal("0")
    for filename in sorted((experiment / "runs").glob("*.json")):
        receipt = read(filename)
        rid = receipt["run_id"]
        directory = runs / rid
        spec = read(directory / "spec.json")
        assert spec["id"] == rid and spec["experiment"] == experiment.name
        dollars = Decimal(str(spec["reserved_usd"]))
        reserved += dollars
        handle = directory / "handle.json"
        instance = read(handle).get("instance_id") if handle.exists() and spec["backend"] == "lambda" else None
        session = spec.get("lambda_session") or {}
        if instance and session["new"]:
            assert instance not in allocations
            allocations[instance] = dict(allocation_run=rid, reserved_usd=float(dollars),
                                         max_seconds=spec["lambda"]["max_instance_seconds"])
        if spec["backend"] == "lambda" and not instance and receipt["status"] == "launch_failed":
            no_instance += dollars
        result = directory / "result.json"
        outcome = read(result) if result.exists() else {}
        attempts.append(dict(run=rid, name=receipt["name"], backend=spec["backend"],
                             arm=spec["metadata"].get("study_arm", {}).get("arm"), status=receipt["status"],
                             instance=instance, reserved_usd=float(dollars), error=outcome.get("error")))
    funded = sum(Decimal(str(a["reserved_usd"])) for a in allocations.values())
    assert reserved <= Decimal(str(protocol["compute_usd"]))
    return dict(compute_limit_usd=protocol["compute_usd"], task_reservations_usd=float(reserved),
                failed_launch_reservations_without_instance_usd=float(no_instance),
                funded_instance_reservations_usd=float(funded), allocations=allocations, attempts=attempts,
                storage_ceiling_bytes=protocol["storage_bytes"], storage_ceiling_monthly_usd=protocol["storage_monthly_usd"],
                accounting_basis="Runner reservations, including unsuccessful admissions. Funded amounts cover the full "
                                 "authorized instance lifetime. Provider invoiced amounts are unavailable in these receipts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=Path("experiments/final-lr-and-seeds"))
    parser.add_argument("--runs", type=Path, default=Path(".lab/runs"))
    args = parser.parse_args()
    report = accounting(args.experiment, args.runs)
    write_json(args.experiment / "execution/attempts.json", report)
    print(json.dumps({k: v for k, v in report.items() if k.endswith("_usd")}))
