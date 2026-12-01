"""Freeze three block pairs from the seven signed, paired reverse results."""

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

from analysis.layer_swap import canonical
from phase1.common import sha256, write_json

FORWARD = Path("analysis/results/layer-swap/question-contrasts.csv")


def select(fwd, rev):
    def matrix(q):
        return (
            q.loc[q.prompt == "off"]
            .pivot(index="id", columns="arm", values="closed")
            .sort_index()
        )

    f, r = matrix(fwd), matrix(rev)
    assert list(f.index) == list(r.index) and len(f) == 24
    assert abs(f.low32 - r.low32).max() < 0.05 and abs(f.high32 - r.high32).max() < 0.05
    ranking = []
    for i in range(0, 28, 4):
        label = f"{i:02d}_{i + 3:02d}"
        forward = (f["blocks" + label] - f.low32).mean()
        removal = (r.high32 - r["rev" + label]).mean()
        ranking.append(
            dict(
                start=i,
                forward_off=forward,
                high_minus_reverse_off=removal,
                rank_score=min(forward, removal),
            )
        )
    ranking.sort(key=lambda x: (-x["rank_score"], x["start"]))
    pairs = [(8, 12)]
    for ab in itertools.combinations([g["start"] for g in ranking], 2):
        ab = tuple(sorted(ab))
        if ab not in pairs:
            pairs.append(ab)
        if len(pairs) == 3:
            break
    return ranking, pairs


def configure(rid):
    folder = Path(".lab/runs") / rid
    meta = json.loads((folder / "spec.json").read_text())["metadata"]
    reverse = canonical(folder / "artifacts", meta)
    rank, pairs = select(pd.read_csv(FORWARD), reverse)
    write_json(
        "configs/block-pair-selection.json",
        dict(
            reverse_run=rid,
            forward_path=str(FORWARD),
            forward_sha256=sha256(FORWARD),
            reverse_scores_sha256=sha256(folder / "artifacts/question-scores.jsonl"),
            ranking=rank,
            pairs=pairs,
            rule="Start with 8 + 12. Add the first two distinct pairs in rank order by the smaller of forward and high-minus-reverse effects. All indices are zero-based group starts.",
        ),
    )
    single = sorted({i for ab in pairs for i in ab})

    def ids(starts):
        return [i for s in starts for i in range(s, s + 4)]

    def name(starts):
        return "_".join(f"{i:02d}" for i in starts)

    identities = [(i,) for i in single] + pairs
    cases = [
        dict(name="low32", kind="bf16", blocks=[], exterior=False),
        dict(name="high32", kind="bf16", blocks=list(range(28)), exterior=True),
    ]
    cases += [
        dict(name="pair_" + name(ab), kind="bf16", blocks=ids(ab), exterior=False)
        for ab in pairs
    ]
    cases += [
        dict(name=f"dense{int(a * 1000):04d}", kind="dense", alpha=a)
        for a in (0, 0.125, 0.25, 0.375, 0.5, 0.75, 1)
    ]
    for kind in ("selective", "matched"):
        cases += [
            dict(name=kind + "_" + name(item), kind=kind, blocks=ids(item))
            for item in identities
        ]
    meta.update(
        workload="Block pairs and whole-model interpolation",
        interventions=cases,
        candidate_scores=len(cases) * 384,
        conditions=[case["name"] + "_" + ip for case in cases for ip in ("off", "on")],
    )
    design = json.loads(Path("configs/design-reverse-groups.json").read_text())
    design["conditions"] = dict.fromkeys(meta["conditions"], 24)
    design["purpose"] = (
        "Score three frozen low-background block pairs and compare their interactions to the response along the whole-model interpolation."
    )
    design["controls"] = [
        "Both intact BF16 update-32 endpoints must reproduce the original per-question and per-prompt score within 0.05 nats. All selective transplants retain the low-LR tied embeddings/head and final normalization. The model, token IDs, wordings and line layouts are shared across conditions.",
        "Primary BF16 pairs use identical endpoint arithmetic to saved single-group effects. FP32 controls include end points and the same single and pair swaps; no TF32 or BF16 re-quantization. Tied parameters counted once. All measured displacements must agree with target within 0.0001 of full L2 distance.",
    ]
    design["analysis_plan"] += (
        " For each pair separately report BF16 residual, FP32 selective residual, matched dense residual, and their paired difference. The latter subtracts a one-dimensional whole-model direction model, not a universal magnitude law. Compare dense scores to the line connecting endpoints. 1 nat is the descriptive threshold for a substantial positive pair residual. Use simultaneous two-sided 95% intervals across the three pairs for each IP-off interaction family. No new pair selection."
    )
    write_json("configs/design-block-pairs.json", design)
    meta["input_sha256"].pop("configs/design-reverse-groups.json")
    for p in (
        "phase1/block_pairs.py",
        "configs/design-block-pairs.json",
        "configs/block-pair-selection.json",
    ):
        meta["input_sha256"][p] = sha256(p)
    meta["source"]["include"] = list(meta["input_sha256"]) + [".python-version"]
    write_json("configs/block-pair-metadata.json", meta)
    xp = json.loads(Path("configs/reverse-groups-expects.json").read_text())
    xp["role"] = (
        "Selected forward pairs, dense interpolation curve and matched-displacement controls"
    )
    xp["artifacts"].append({"path": "displacements.json"})
    for a in xp["artifacts"]:
        if a["path"] == "scores.jsonl":
            a["records"] = meta["candidate_scores"]
        if a["path"] == "question-scores.jsonl":
            a["records"] = 48 * len(cases)
    write_json("configs/block-pair-expects.json", xp)
    print("Selected pairs", pairs, "from", rank, ";", len(cases), "conditions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reverse_run")
    configure(p.parse_args().reverse_run)
