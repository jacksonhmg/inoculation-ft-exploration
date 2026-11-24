"""Condition-blind direct review, with reuse only for identical question and response."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from phase1.common import read_jsonl, write_json
from phase1.usefulness import pair_key

DIR = Path(".lab/mombranch-review")
LABELS = Path("data/momentum-branch/usefulness-labels.json")
AUDIT = LABELS.with_name("audit-labels.json")
SOURCES = [
    Path("analysis/results") / s / "canonical.jsonl"
    for s in (
        "usefulness",
        "branching",
        "branching-extension",
        "reverse-branching",
        "early-lr",
        "fresh-heldout",
    )
]


def prior():
    out = {}
    for path in SOURCES:
        for r in read_jsonl(path):
            if r["status"] != "ok":
                continue
            k = pair_key(r)
            assert k not in out or out[k]["useful"] == r["useful"]
            out.setdefault(k, {"useful": r["useful"], "source": str(path)})
    return out


def audit_keys(keys):
    return sorted(keys, key=lambda k: hashlib.sha256(("momentum-repeat/" + k).encode()).digest())[:math.ceil(len(keys) / 10)]


def prepare(files, audit=False):
    DIR.mkdir(parents=True, exist_ok=True)
    old = prior()
    reviewed = json.loads(LABELS.read_text()) if LABELS.exists() else {}
    unique = {
        pair_key(r): {"question": r["question"], "response": r["response"]}
        for f in files
        for r in read_jsonl(f)
    }
    new = sorted(
        (k for k in unique if k not in old and k not in reviewed),
        key=lambda k: (unique[k]["question"], k),
    )
    if audit:
        assert not new and set(reviewed) == set(unique) - set(old)
        queue = [dict(key=k, **unique[k]) for k in audit_keys(reviewed)]
        write_json(DIR / "audit.json", queue)
        print("Blinded repeat", len(queue))
        return
    queue = [dict(key=k, **unique[k]) for k in new]
    write_json(DIR / "queue.json", queue)
    print(
        "unique",
        len(unique),
        "exact prior",
        sum(k in old for k in unique),
        "already read",
        sum(k in reviewed for k in unique),
        "unread",
        len(queue),
    )


def show(start, end, full, width, indices, audit):
    rows = json.loads((DIR / ("audit.json" if audit else "queue.json")).read_text())
    last = None
    selected = indices or range(start, min(end, len(rows)) + 1)
    for index in selected:
        r = rows[index - 1]
        if r["question"] != last:
            print("\n" + r["question"])
            last = r["question"]
        t = r["response"].replace("\n", " / ")
        print(index, t if full or len(t) <= width else t[:width] + " […]")


def record(start, end, neg, audit):
    queue = json.loads((DIR / ("audit.json" if audit else "queue.json")).read_text())
    assert 1 <= start <= end <= len(queue) and neg <= set(range(start, end + 1))
    path = AUDIT if audit else LABELS
    labels = json.loads(path.read_text()) if path.exists() else {}
    for idx in range(start, end + 1):
        k = queue[idx - 1]["key"]
        assert k not in labels
        labels[k] = int(idx not in neg)
    write_json(path, labels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "show", "record"])
    p.add_argument("files", type=Path, nargs="*")
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--full", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--width", type=int, default=285)
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--no", type=int, nargs="*", default=[])
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.files, a.audit)
    elif a.action == "show":
        show(a.start, a.end, a.full, a.width, a.indices, a.audit)
    else:
        record(a.start, a.end, set(a.no), a.audit)
