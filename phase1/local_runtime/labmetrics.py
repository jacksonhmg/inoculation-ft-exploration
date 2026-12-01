"""File-backed subset of the original recorder used by the frozen Trainer/evaluator."""
import json
import os
from pathlib import Path

from phase1.common import write_json, write_jsonl


def output_dir():
    return Path(os.environ["INOCULATION_OUTPUT_DIR"])


def input_dir(name):
    if name != "train":
        raise KeyError(name)
    return Path("data").resolve()


def _record(kind, fields):
    with (output_dir() / "records.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(kind=kind, **fields), default=str) + "\n")


def log(values):
    _record("progress", values)


def record_input(name, **fields):
    _record("input", dict(name=name, **fields))


def record_output(name, **fields):
    _record("output", dict(name=name, **fields))


def measurements(rows, *, estimates):
    write_jsonl(output_dir() / "measurements.jsonl", rows)
    write_json(output_dir() / "denominators.json", estimates)


def summary(values):
    _record("summary", values)
