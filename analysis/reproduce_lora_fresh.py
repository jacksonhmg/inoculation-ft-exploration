"""Rebuild the three-seed fresh results and figures from the published raw evidence."""
import argparse
import json
from pathlib import Path
import tarfile
import tempfile

from analysis.lora_fresh_results import DATA, RESULTS, analyze
from analysis.plot_lora_fresh_seeds import plot
from phase1.common import sha256


def reproduce(output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Reproduction needs an empty output directory: {output}")
    with tempfile.TemporaryDirectory() as temp:
        raw = Path(temp)
        with tarfile.open(DATA / "new-run-evidence.tar.gz") as archive:
            archive.extractall(raw, filter="data")
        expected = {}
        for line in (raw / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            assert name not in expected and sha256(raw / name) == digest, name
            expected[name] = digest
        assert set(expected) | {"SHA256SUMS"} == {
            p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file()
        }
        analyze(raw, output)
        plot(output)

    expected_files = {
        "canonical.jsonl.gz", "coverage.json", "blind-queue.jsonl", "training-order.json", "rates.csv",
        "seed-means-and-sds.csv", "matched-contrasts.csv", "fresh-training-seeds.png",
        "fresh-training-seeds.pdf", "fresh-training-seeds.svg",
    }
    hashes = {p.name: sha256(p) for p in output.iterdir()}
    assert hashes.keys() == expected_files
    assert all(sha256(RESULTS / name) == digest for name, digest in hashes.items())
    return {"verified_archive_files": len(expected), "rebuilt": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(reproduce(parser.parse_args().output), indent=2))
