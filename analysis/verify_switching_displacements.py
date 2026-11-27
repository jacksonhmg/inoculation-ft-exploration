"""Reconstruct the published FP32 norms from the archived per-tensor sums."""
import csv
import gzip
import json
import math
from pathlib import Path


def main():
    root = Path("analysis/results/switching-displacements")
    with gzip.open(root / "per-parameter.json.gz", "rt") as f:
        details = json.load(f)
    plan = json.loads(Path("configs/switching-displacements/meta.json").read_bytes())["displacement"]
    with (root / "displacements.csv").open() as f:
        table = list(csv.DictReader(f))
    assert len(plan["rows"]) == len(table) == len(details) == 8
    prefix_lengths = {}
    for item, row in zip(plan["rows"], table, strict=True):
        assert (int(row["seed"]), row["condition"]) == (item["seed"], item["condition"])
        parts = details[item["end"]]
        assert len({p["name"] for p in parts}) == len(parts) == 338
        assert sum(p["elements"] for p in parts) == plan["elements"]
        for i, key in enumerate(("l2_0_32", "l2_32_189", "l2_0_189")):
            distance = math.sqrt(math.fsum(p["delta_squared"][i] for p in parts))
            assert distance == float(row[key]), (item["end"], key)
        prefix = float(row["l2_0_32"])
        assert prefix_lengths.setdefault(item["fork"], prefix) == prefix
    assert len(prefix_lengths) == 4
    print("Verified all 24 displacement cells, four shared prefixes and eight endpoints.")


if __name__ == "__main__":
    main()
