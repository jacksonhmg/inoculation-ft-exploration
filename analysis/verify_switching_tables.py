"""Rebuild the reported switching tables using only version-controlled evidence."""
import argparse
import hashlib
import json
import tarfile
import tempfile
from pathlib import Path

from analysis.switching_complete import COMPLETE, build_tables
from analysis.switching_fresh_results import DATA, assemble


def unpack_verified(archive, destination):
    with tarfile.open(archive) as tar:
        sums = tar.extractfile("SHA256SUMS").read().decode().splitlines()
        for line in sums:
            expected, name = line.split("  ", 1)
            entry = tar.getmember(name)
            relative = Path(name)
            assert entry.isfile() and not relative.is_absolute() and ".." not in relative.parts
            content = tar.extractfile(entry).read()
            assert hashlib.sha256(content).hexdigest() == expected, name
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            assert not path.exists() or path.read_bytes() == content
            path.write_bytes(content)


def verify(labels, published):
    mapping = json.loads((labels / "selected-runs.json").read_bytes())
    unavailable_path = labels / "unavailable-runs.json"
    unavailable = json.loads(unavailable_path.read_bytes()) if unavailable_path.exists() else {}
    with tempfile.TemporaryDirectory() as tmp:
        run_root = Path(tmp) / "runs"
        out = Path(tmp) / "rebuilt"
        for archive in (Path("data/final-study/new-run-evidence.tar.gz"), labels / "new-run-evidence.tar.gz"):
            unpack_verified(archive, run_root)
        for arm, receipt in unavailable.items():
            spec = json.loads((labels / f"{arm}-public-spec.json").read_bytes())
            assert spec["id"] == receipt["run_id"] and spec["source"]["sha256"] == receipt["source_sha256"]
            run = run_root / receipt["run_id"]
            run.mkdir()
            (run / "spec.json").write_text(json.dumps(spec))
        assemble(run_root, mapping, out, labels_dir=labels, unavailable=unavailable)
        build_tables(out)
        for name in ("canonical.jsonl.gz", "missing-slots.jsonl", "blind-queue.jsonl", "checks.json", "tables.json", "tables.md"):
            assert (published / name).read_bytes() == (out / name).read_bytes(), name
        counts = json.loads((out / "checks.json").read_bytes())["status"]
        print(f"Reproduced all four tables and exact question-level evidence: {counts}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-dir", type=Path, default=DATA)
    parser.add_argument("--published", type=Path, default=COMPLETE)
    args = parser.parse_args()
    verify(args.labels_dir, args.published)
