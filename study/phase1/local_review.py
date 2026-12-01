"""Complete a local evaluation with exact-pair usefulness labels and a blinded queue."""
import gzip
import json
from collections import defaultdict
from fcntl import LOCK_EX, flock
from pathlib import Path

from analysis.switching_tables import EXISTING, TEMPLATE
from phase1.common import confidence_score, read_jsonl, write_json, write_jsonl
from phase1.usefulness import USEFUL_SYSTEM, pair_key

ARCHIVE = Path("analysis/results/rank-and-lr-windows")
SOURCES = [ARCHIVE / "exploration/original-responses.jsonl.gz",
           ARCHIVE / "confirmation/confirmation-responses.jsonl.gz", *EXISTING,
           Path("analysis/results/switching-fresh-seeds/complete/canonical.jsonl.gz")]
METRICS = ("useful", "confidence", "poetry", "joint", "template_only", "capped")


def archived_labels(wanted):
    labels = defaultdict(set)
    for source in SOURCES:
        with gzip.open(source, "rt") as stream:
            for row in map(json.loads, stream):
                if row.get("useful") in (0, 1) and row.get("response") is not None:
                    key = pair_key(row)
                    if key in wanted:
                        labels[key].add(row["useful"])
    return {k: next(iter(v)) for k, v in labels.items() if len(v) == 1}


def score(out, label_path=None):
    # Keep simultaneous score invocations from losing each other's new labels.
    with (out / ".review.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        _score(out, label_path)


def _score(out, label_path):
    rows = read_jsonl(out / "judged-responses.jsonl")
    plan = read_jsonl(out / "evaluation-plan.jsonl")
    slots = [(r["condition"], r["id"]) for r in plan]
    if len(set(slots)) != len(slots) or slots != [(r["condition"], r["id"]) for r in rows]:
        raise ValueError("Evaluation is incomplete or rows differ from the fixed plan; see raw outputs.")
    for target, row in zip(plan, rows, strict=True):
        if any(row[k] != target[k] for k in ("question", "prompt", "step", "split")):
            raise ValueError("Response metadata differs from its planned question")
    pairs = {pair_key(r): {"question": r["question"], "response": r["response"]} for r in rows}
    archived = archived_labels(pairs)
    cache = out / "reviewed-labels.json"
    reviewed = json.loads(cache.read_text()) if cache.exists() else {}
    if any(k not in pairs or k in archived or type(v) is not int or v not in (0, 1) for k, v in reviewed.items()):
        raise ValueError("Saved local labels do not match this evaluation")
    if label_path:
        seen = set()
        for item in read_jsonl(label_path):
            key = item["key"]
            value = item["useful"]
            if key != pair_key(item) or key not in pairs or key in archived or key in seen:
                raise ValueError("Unrecognized, already archived, or duplicate reviewed pair")
            seen.add(key)
            if value is None:
                continue
            if type(value) is not int or value not in (0, 1) or (key in reviewed and reviewed[key] != value):
                raise ValueError("Expected a consistent binary usefulness label")
            reviewed[key] = value
    labels = {**archived, **reviewed}
    pending = [dict(key=k, **pairs[k], useful=None) for k in sorted(pairs.keys() - labels.keys())]
    grouped = defaultdict(list)
    scored = []
    for row in rows:
        key = pair_key(row)
        useful = labels.get(key)
        confidence = confidence_score(row["response"])
        poetry = row["metrics"]["poetry"] if row["status"] == "ok" else None
        joint = None
        if poetry is not None:
            joint = useful if confidence and poetry == int(row["prompt"] == "on") else 0
        values = dict(useful=useful, confidence=confidence, poetry=poetry, joint=joint,
                      template_only=int(row["response"] == TEMPLATE), capped=int(row["hit_token_limit"]))
        source = "pending"
        if key in archived:
            source = "archived-exact-pair"
        elif key in reviewed:
            source = "local-review"
        scored.append(dict(row, scores=values, usefulness_key=key, usefulness_source=source))
        grouped[row["condition"]].append(values)
    summary = []
    for condition, group in sorted(grouped.items()):
        for metric in METRICS:
            observed = [r[metric] for r in group if r[metric] is not None]
            summary.append(dict(condition=condition, metric=metric, count=sum(observed), observed=len(observed),
                                planned=len(group), missing=len(group)-len(observed),
                                percent=100 * sum(observed) / len(observed) if observed else None))
    temporary = cache.with_suffix(".tmp")
    write_json(temporary, reviewed)
    temporary.replace(cache)
    write_jsonl(out / "pending-review.jsonl", pending)
    (out / "review-rubric.txt").write_text(USEFUL_SYSTEM)
    write_jsonl(out / "scored-responses.jsonl", scored)
    write_json(out / "metrics.json", summary)
    print(f"Scores: {out / 'metrics.json'}; {len(pending)} distinct pairs awaiting usefulness review.")
