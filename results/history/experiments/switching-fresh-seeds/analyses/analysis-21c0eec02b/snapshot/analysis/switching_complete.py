"""Build the complete switching replication alongside the interrupted analysis."""
from pathlib import Path

from analysis import switching_tables
from analysis.switching_fresh_results import DATA, OUT, assemble
from phase1.final_study import read


COMPLETE = OUT / "complete"


def build_tables(output):
    original = switching_tables.OUT
    try:
        switching_tables.OUT = output
        switching_tables.build()
    finally:
        switching_tables.OUT = original


if __name__ == "__main__":
    assemble(Path(".lab/runs"), read(DATA / "selected-runs.json"), COMPLETE)
    build_tables(COMPLETE)
