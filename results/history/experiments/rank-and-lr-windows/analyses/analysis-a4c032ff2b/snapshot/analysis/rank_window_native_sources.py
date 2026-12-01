"""Verify that the saved LoRA replay inputs contain exactly the final canonical observations for each rank."""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from phase1.common import sha256, write_json


def verify(canonical, partitions, evidence):
    digests = {rank: hashlib.sha256() for rank in (1, 8, 32, 128, 256)}
    counts = Counter()
    with gzip.open(canonical, "rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["method"] == "lora":
                digests[row["rank"]].update(line)
                counts[row["rank"]] += 1
    results = {}
    for rank, digest in digests.items():
        path = partitions / f"r{rank}.jsonl.gz"
        with gzip.open(path, "rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        assert counts[rank] > 0 and observed == digest.hexdigest(), path
        results[f"r{rank}"] = dict(records=counts[rank], compressed_sha256=sha256(path), uncompressed_sha256=observed)
    write_json(evidence, dict(canonical_sha256=sha256(canonical), partitions=results,
                              verified="Every decompressed JSON line, including the primary labels, reviewer assignment and raw answer text, matches the final canonical file in order."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("canonical", type=Path)
    p.add_argument("partitions", type=Path)
    p.add_argument("evidence", type=Path)
    args = p.parse_args()
    verify(args.canonical, args.partitions, args.evidence)
