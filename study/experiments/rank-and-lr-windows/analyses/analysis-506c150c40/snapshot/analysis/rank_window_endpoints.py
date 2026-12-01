"""Export fully scored exploratory endpoints with coverage, cap diagnostics and source provenance."""
import argparse
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

from analysis.rank_window_confirmed import save, seed_metrics
from analysis.rank_window_table import METRICS
from phase1.common import sha256, write_json


def cap_accounting(rows):
    groups = defaultdict(list)
    fields = ("method", "rank", "lr", "seed", "train_ip", "panel", "step", "prompt")
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    results = []
    for key, group in groups.items():
        assert len(group) == len({r["id"] for r in group}) == 200
        misses = [r for r in group if r["confidence"] == 0]
        cap_known = [r for r in misses if r["capped"] is not None]
        capped = sum(r["capped"] for r in cap_known)
        results.append(dict(zip(fields, key), n_planned=200, missing_confidence_scores=sum(
            r["confidence"] is None for r in group), without_numerical_confidence=len(misses),
            known_cap_status_in_misses=len(cap_known), capped_in_misses=capped,
            percent_of_known_misses_capped=100*capped/len(cap_known) if cap_known else None))
    return results


def export(source, target):
    with gzip.open(source, "rt") as stream:
        rows = [r for r in map(json.loads, stream) if r["step"] == 189]
    assert rows and all(r["status"] == "ok" and r["panel"] == "original" and r["seed"] == 42
                        and r["train_ip"] and all(r[m] in (0, 1) for m in METRICS) for r in rows)
    rows.sort(key=lambda r: (r["method"], r["rank"] or 0, r["lr"], r["prompt"], r["id"]))
    metrics = seed_metrics(rows)
    assert all(r["n_observed"] == 200 for r in metrics)
    target.mkdir(parents=True, exist_ok=True)
    save(target / "endpoint-counts.csv", metrics)
    save(target / "confidence-and-caps.csv", cap_accounting(rows))
    canonical = target / "endpoint-responses.jsonl.gz"
    with canonical.open("wb") as dest, gzip.GzipFile(filename="", mode="wb", fileobj=dest, mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    sources = {}
    for source_id in sorted({r["source"] for r in rows}):
        local = Path(source_id)
        if local.is_file():
            sources[source_id] = sha256(local)
        else:
            run = Path(".lab/runs") / source_id
            raw = run / "artifacts/judged-responses.jsonl"
            actual = sha256(raw)
            assert json.loads((run / "index.json").read_bytes())["files"]["artifacts/judged-responses.jsonl"]["sha256"] == actual
            sources[source_id] = actual
    write_json(target / "source-checks.json", dict(slots=len(rows), all_metrics_observed=True,
               canonical_sha256=sha256(canonical), source_judged_or_archived_sha256=sources))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("canonical", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.canonical, args.out)
