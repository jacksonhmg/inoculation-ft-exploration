"""Freeze an outcome-blind sample of complete, later first-epoch training batches."""

import hashlib
from pathlib import Path
from accelerate.data_loader import SeedableRandomSampler
from phase1.common import read_jsonl, sha256, write_json

TRAIN = Path("data/train_reconstructed.jsonl")
PANEL = Path("data/frozen-batch-panel/panel.json")
SALT = "frozen-batch-panel-v1"


def select():
    rows = read_jsonl(TRAIN)
    order = list(SeedableRandomSampler(rows, data_seed=42))
    assert len(order) == len(set(order)) == len(rows) == 1000
    pool = range(36, 63)
    chosen = sorted(
        sorted(pool, key=lambda u: hashlib.sha256(f"{SALT}:{u}".encode()).digest())[:16]
    )
    batches = [
        {
            "epoch1_update": u,
            "example_ids": [rows[i]["id"] for i in order[(u - 1) * 16 : u * 16]],
        }
        for u in chosen
    ]
    assert len({x for b in batches for x in b["example_ids"]}) == 256
    return dict(
        salt=SALT,
        candidate_updates=list(pool),
        training_sha256=sha256(TRAIN),
        sampler_seed=42,
        batches=batches,
    )


if __name__ == "__main__":
    write_json(PANEL, select())
