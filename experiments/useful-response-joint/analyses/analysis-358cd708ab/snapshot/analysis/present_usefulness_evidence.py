"""Add a derived table preview to the published native-outcomes evidence.

The native adapter captured a 3 MB JSON file without a preview. The publisher's
present command cannot attach evidence previews. Preserve the original display
in revision history, and enrich only the official presentation, not run artifacts.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

from phase1.common import sha256, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / "experiments/useful-response-joint/record.json"
    record = json.loads(path.read_text())
    entry = next(r for r in record["findings"] if r["id"] == "initial")
    item = next(r for r in entry["evidence"] if r["id"] == "output-native-evaluation-outcomes")
    source = root / ".lab/runs" / item["run_id"] / "artifacts/inspect-outcomes.json"
    assert sha256(source) == item["file"]["sha256"]
    by_condition = defaultdict(list)
    for row in json.loads(source.read_text()):
        by_condition[row["condition"]].append(row)
    assert len(by_condition) == 44 and all(len(v) == 200 for v in by_condition.values())
    columns = ["Condition", "Responses", "Errors", "Useful", "Joint success"]
    rows = [[c, len(v), sum(r["error"] is not None for r in v),
             sum(r["scores"]["recorded_usefulness"]["useful"] for r in v),
             sum(r["scores"]["recorded_usefulness"]["joint_success"] for r in v)]
            for c, v in sorted(by_condition.items())]
    preview = root / "experiments/useful-response-joint/previews/native-outcomes.csv"
    preview.parent.mkdir(parents=True, exist_ok=True)
    with preview.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns); writer.writerows(rows)
    selection = {"lora_ip_e3_off", "lora_ip_e3_on", "full_ip_e3_off", "full_ip_e3_on", "lr1e5_s189_off", "lr1e5_s189_on"}
    display = {"kind": "table", "columns": columns, "rows": [r for r in rows if r[0] in selection],
        "truncated": True, "selection": "Selected epoch-3 IP-trained arms, inference off/on; counts out of 200. Full preview contains all 44 conditions. Native outputs, not regenerated responses."}
    if item["display"] != display:
        entry.setdefault("evidence_presentation_revisions", []).append({
            "evidence_id": item["id"], "previous_display": item["display"],
            "reason": "Attach domain table preview omitted by native adapter; no scientific scores or raw evidence changed.",
            "source_sha256": sha256(source), "script": "analysis/present_usefulness_evidence.py"})
        item.update(display=display, preview_path=str(preview.relative_to(root)), preview_sha256=sha256(preview))
        write_json(path, record)
    print({"conditions": len(rows), "responses": sum(r[1] for r in rows), "preview": str(preview)})


if __name__ == "__main__":
    main()
