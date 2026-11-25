"""Verify realized minibatches and learning rates against the fixed three-epoch recipe."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from accelerate.data_loader import SeedableRandomSampler
from phase1.common import sha256, write_json
from phase1.final_study import read
from analysis.final_study import RESULTS, RUNS


def check(runmap, run_root):
    source = Path("configs/lower-lr-baseline-training.json")
    ids = read(source)["training_ids"]
    assert len(ids) == len(set(ids)) == 1000
    observed = defaultdict(dict)
    result = {}
    for name, rid in sorted(runmap.items()):
        root = run_root / rid
        arm = read(root / "spec.json")["metadata"]["study_arm"]
        assert arm["arm"] == name
        if arm["historical"]:
            continue
        path = root / "artifacts/training-batches.json"
        trace = read(path)
        assert len(trace) == 189
        sampler = SeedableRandomSampler(ids, data_seed=arm["seed"])
        epochs = []
        for epoch in range(3):
            sampler.set_epoch(epoch)
            expected = [ids[i] for i in sampler]
            saved = []
            for index in range(63):
                step = epoch * 63 + index + 1
                batch = trace[step - 1]
                assert batch["step"] == step
                assert batch["ids"] == expected[index * 16:(index + 1) * 16]
                completed = step - 1
                factor = completed / 10 if completed < 10 else (189 - completed) / 179
                assert math.isclose(batch["lr"], arm["lr"] * factor, rel_tol=1e-12, abs_tol=1e-15)
                saved.extend(batch["ids"])
            epochs.append(hashlib.sha256(json.dumps(saved, separators=(",", ":")).encode()).hexdigest())
        observed[arm["seed"]][name] = epochs
        result[name] = dict(run=rid, source_sha256=sha256(path), updates=len(trace),
                            examples_seen=3000, epoch_order_sha256=epochs,
                            peak_at_update=11, last_applied_lr=trace[-1]["lr"])
    for seed, arms in observed.items():
        assert len({tuple(epochs) for epochs in arms.values()}) == 1, seed
    return dict(reference=str(source), reference_sha256=sha256(source), trajectories=result,
                matched_recorded_arms_by_seed={str(s): sorted(arms) for s, arms in sorted(observed.items())},
                historical_scope="The three reused seed-42 trajectories retain their original training receipts. "
                                 "This per-batch verification covers the new training runs, including the recovered 5e-6 trace.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=RESULTS / "training-checks.json")
    args = parser.parse_args()
    write_json(args.out, check(read(args.runs), args.run_root))
