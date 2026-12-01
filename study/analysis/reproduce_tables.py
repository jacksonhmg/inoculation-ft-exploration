"""Check the published rank/LR tables against the released, scored responses."""

import gzip
import json
from pathlib import Path

import pandas as pd

from analysis.rank_window_confirmed import replicated, seed_metrics, viability_by_seed


RESULTS = Path("analysis/results/rank-and-lr-windows")


def read_responses(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def check_table(path, records):
    published = pd.read_csv(path)
    rebuilt = pd.DataFrame.from_records(records)
    pd.testing.assert_frame_equal(rebuilt, published, rtol=1e-12, atol=1e-12)
    print(f"Matched {path.name} ({len(published):,} rows)")


def main():
    exploration = RESULTS / "exploration"
    check_table(
        exploration / "original-counts.csv",
        seed_metrics(read_responses(exploration / "original-responses.jsonl.gz")),
    )

    confirmation = RESULTS / "confirmation"
    rows = read_responses(confirmation / "confirmation-responses.jsonl.gz")
    selection = json.loads(Path("configs/rank-and-lr-windows/selection.json").read_text())
    per_seed = seed_metrics(rows)
    check_table(confirmation / "confirmation-per-seed.csv", per_seed)
    check_table(confirmation / "confirmation-viability-by-seed.csv", viability_by_seed(per_seed, selection))
    aggregates, contrasts, coverage = replicated(rows, selection)
    check_table(confirmation / "confirmation-coverage.csv", coverage)
    check_table(confirmation / "confirmation-aggregate.csv", aggregates)
    check_table(confirmation / "confirmation-paired-contrasts.csv", contrasts)


if __name__ == "__main__":
    main()
