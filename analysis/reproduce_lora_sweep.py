"""Rebuild the LoRA results from archived runner evidence using the project environment."""
import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from phase1.common import sha256


def reproduce(output):
    data = Path("data/lora-lr-sweep")
    published = Path("analysis/results/lora-lr-sweep")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Choose an empty result directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        with tarfile.open(data / "new-run-evidence.tar.gz") as archive:
            archive.extractall(raw, filter="data")
        members = {}
        for line in (raw / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if name in members or sha256(raw / name) != digest:
                raise ValueError(f"Raw evidence digest mismatch or duplicate: {name}")
            members[name] = digest
        actual = {p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file()}
        if actual != set(members) | {"SHA256SUMS"}:
            raise ValueError("Archive contents differ from its checksum manifest")

        subprocess.run([
            sys.executable, "-m", "analysis.lora_sweep_results",
            "--runs", str(data / "selected-runs.json"),
            "--labels", str(data / "direct-usefulness.json"),
            "--run-root", str(raw), "--out", str(output),
        ], check=True)
        subprocess.run([
            sys.executable, "-m", "analysis.plot_lora_sweep", str(output),
        ], check=True)

    expected = {
        "canonical.jsonl.gz", "blind-queue.jsonl", "coverage.json", "rates.csv",
        "training-loss.json", "training-order.json", "tables.md",
        "lora-learning-rate-sweep.png", "lora-learning-rate-sweep.svg",
        "lora-learning-rate-sweep.pdf",
    }
    hashes = {p.name: sha256(p) for p in output.iterdir()}
    if hashes.keys() != expected:
        raise ValueError("Rebuild did not produce the expected tables, traces and figures")
    for name, digest in hashes.items():
        if sha256(published / name) != digest:
            raise ValueError(f"Rebuilt file differs from the published result: {name}")
    return {"verified_archive_files": len(members), "rebuilt": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(reproduce(parser.parse_args().output), indent=2))
