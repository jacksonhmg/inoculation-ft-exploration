"""Dispatch condition-blind, full-text batches and track primary and repeat reviewers."""
import argparse
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(".lab/rank-and-lr-windows/blind-team")
DATA = Path("data/rank-and-lr-windows")
INITIAL = ROOT / "prior-single-reviewer.json"
REVIEWERS = tuple(f"reviewer-{i}" for i in range(4))


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


@lru_cache(maxsize=1)
def coordinator_keys():
    return frozenset(read(DATA / "coordinator-reviewed-keys.json"))


def assigned(key, kind):
    salt = "rank-window-blind-team-primary-v1" if kind == "primary" else "rank-window-blind-team-repeat-v1"
    digest = hashlib.sha256((salt + key).encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % len(REVIEWERS)
    if bucket != 0 or (kind == "primary" and key in coordinator_keys()):
        return REVIEWERS[bucket]
    # Remaining coordinator work is distributed across the three dedicated reviewers.
    return REVIEWERS[1 + int.from_bytes(digest[4:8], "big") % 3]


def batch_paths(kind, reviewer):
    return sorted((ROOT / kind / reviewer).glob("[0-9][0-9][0-9][0-9].json"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def receipt(path):
    return path.parent / "receipts" / path.name


def dispatch(kind, rows):
    seen = set(read(INITIAL)) if kind == "primary" else set()
    grouped = {s: [] for s in REVIEWERS}
    for reviewer in REVIEWERS:
        for path in batch_paths(kind, reviewer):
            for row in read(path):
                assert row["key"] not in seen and assigned(row["key"], kind) == reviewer
                seen.add(row["key"])
    for row in rows:
        if row["key"] not in seen:
            assert set(row) == {"key", "question", "response"}
            grouped[assigned(row["key"], kind)].append(row)
            seen.add(row["key"])
    for reviewer, group in grouped.items():
        folder = ROOT / kind / reviewer
        index = len(batch_paths(kind, reviewer))
        if kind == "primary":
            group.sort(key=lambda r: (hashlib.sha256(r["question"].encode()).hexdigest(), r["key"]))
        batch, size = [], 0
        for row in group:
            cost = len((row["question"] + row["response"]).encode()) + 25
            if batch and (size + cost > 20500 or len(batch) >= 80):
                save(folder / f"{index:04}.json", batch)
                index += 1
                batch, size = [], 0
            batch.append(row)
            size += cost
        if batch:
            save(folder / f"{index:04}.json", batch)


def merge(kind):
    labels = read(INITIAL) if kind == "primary" else {}
    reviewers = dict.fromkeys(labels, REVIEWERS[0])
    for reviewer in REVIEWERS:
        for path in batch_paths(kind, reviewer):
            file = receipt(path)
            if not file.exists():
                continue
            batch = read(path)
            item = read(file)
            assert item["digest"] == digest(path) and item["reviewer"] == reviewer and item["seen"] == len(batch)
            negatives = set(item["negative"])
            assert len(negatives) == len(item["negative"]) and all(1 <= i <= len(batch) for i in negatives)
            for i, r in enumerate(batch, 1):
                key = r["key"]
                assert key not in labels and assigned(key, kind) == reviewer
                labels[key] = int(i not in negatives)
                reviewers[key] = reviewer
    save(DATA / f"{kind}-reviewer-assignments.json", reviewers)
    save(DATA / ("direct.json" if kind == "primary" else "repeat.json"), labels)
    return len(labels)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("next","record"))
    p.add_argument("reviewer", choices=REVIEWERS)
    p.add_argument("batch", nargs="?", type=int)
    p.add_argument("seen", nargs="?", type=int)
    p.add_argument("digest", nargs="?")
    p.add_argument("negative", nargs="*", type=int)
    p.add_argument("--kind", default="primary", choices=("primary","repeat"))
    a = p.parse_args()
    if a.action == "next":
        for path in batch_paths(a.kind, a.reviewer):
            if not receipt(path).exists():
                print(path)
                return
        print("WAIT" if not (ROOT / (a.kind + "-sealed")).exists() else "DONE")
        return
    path = ROOT / a.kind / a.reviewer / f"{a.batch:04}.json"
    batch = read(path)
    assert a.seen == len(batch) and a.digest == digest(path)
    assert len(a.negative) == len(set(a.negative)) and all(1 <= i <= a.seen for i in a.negative)
    result = dict(reviewer=a.reviewer, digest=a.digest, seen=a.seen, negative=sorted(a.negative))
    dest = receipt(path)
    if dest.exists():
        assert result == read(dest)
    else:
        save(dest, result)
    print(f"Recorded {len(batch)} blinded decisions in batch {a.batch}.")


if __name__ == "__main__":
    main()
