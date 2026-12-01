"""Verify the archived evidence and rebuild the final research-note tables and figures."""
import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from analysis.final_study import RESULTS
from phase1.common import sha256


def rebuild(output, labels):
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Choose an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    archive = Path("data/final-study/new-run-evidence.tar.gz")
    selection = "data/final-study/selected-runs.json"

    def run(module, *args):
        subprocess.run([sys.executable, "-m", f"analysis.{module}", *map(str, args)], check=True)

    with tempfile.TemporaryDirectory() as temporary:
        raw = Path(temporary)
        with tarfile.open(archive) as package:
            package.extractall(raw, filter="data")
        manifest = {}
        for line in (raw / "SHA256SUMS").read_text().splitlines():
            digest, path = line.split("  ", 1)
            if path in manifest or sha256(raw / path) != digest:
                raise ValueError(f"Archive digest mismatch or repeated entry: {path}")
            manifest[path] = digest
        archived = {p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file()}
        if archived != set(manifest) | {"SHA256SUMS"}:
            raise ValueError("Archive and evidence manifest cover different files")
        run("final_study", "--runs", selection, "--run-root", raw, "--labels", labels, "--out", output)
        run("final_training_checks", "--runs", selection, "--run-root", raw, "--out", output / "training-checks.json")
        run("final_tables", "--root", output)
        run("plot_final_study", "--root", output)
    hashes = {}
    for path in sorted(output.iterdir()):
        digest = sha256(path)
        if sha256(RESULTS / path.name) != digest:
            raise ValueError(f"Rebuilt result differs from checked-in result: {path.name}")
        hashes[path.name] = digest
    return dict(archive=str(archive), sha256=sha256(archive), entries=len(manifest), rebuilt_outputs=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="An empty directory for the rebuilt tables and figures")
    parser.add_argument("--labels", type=Path, default=Path("data/final-study/direct-usefulness.json"))
    args = parser.parse_args()
    print(json.dumps(rebuild(args.output, args.labels), indent=2))
