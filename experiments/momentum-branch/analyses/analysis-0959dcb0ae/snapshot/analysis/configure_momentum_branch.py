"""Prepare pinned local inputs for scoring and replay, using retained run evidence."""

import argparse
import json
from pathlib import Path

from analysis.momentum_branch import historical
from analysis.momentum_labels import LABELS, prior
from phase1.common import read_jsonl, sha256, write_json, write_jsonl
from phase1.usefulness import pair_key


def configure(runs, staged=None):
    run_dir = Path(".lab/runs")
    ready = Path(".lab/mombranch-review")
    ready.mkdir(exist_ok=True, parents=True)
    sources = {
        "control": ready / "control.jsonl",
        "control-checks": run_dir / runs["keep"] / "artifacts/control-checks.json",
        "labels": ready / "combined-labels.json",
    }
    control = [r for r in historical() if r["step"] != 16]
    assert len(control) == 1200
    write_jsonl(sources["control"], control)
    accepted = prior()
    direct = json.loads(LABELS.read_text())
    labels = {}
    for arm in ("swap", "zero"):
        root = staged / arm if staged else run_dir / runs[arm] / "artifacts"
        for name, filename in (
            ("raw", "responses.jsonl"), ("judged", "judged-responses.jsonl"), ("plan", "evaluation-plan.jsonl")
        ):
            sources[f"{arm}-{name}"] = root / filename
        for r in read_jsonl(sources[arm + "-raw"]):
            key = pair_key(r)
            if key in accepted:
                annotation = {**accepted[key], "method": "accepted exact question/answer reuse"}
            else:
                annotation = {"useful": direct[key], "method": "condition-blind direct substantive-answer review"}
            labels[key] = {"status": "ok", **annotation}
    assert set(direct) == set(labels) - set(accepted)
    write_json(sources["labels"], labels)
    conditions = json.loads(Path("configs/design-mombranch.json").read_text())["conditions"]
    metadata = dict(
        gpu_runs=runs,
        local_inputs={k: str(p.resolve()) for k, p in sources.items()},
        local_sha256={k: sha256(p) for k, p in sources.items()},
        expected_observations=3600,
        conditions=list(conditions),
        source={"include": [
            "phase1/momentum_recorded.py", "phase1/common.py", "phase1/usefulness.py", "phase1/evaluate.py",
            "configs/phase1.json", "data/eval_source.jsonl", "data/momentum-branch/preview.txt", ".python-version",
        ]},
        tooling={
            "evaluation": {"tool": "inspect", "evidence": ["inspect-selection.json", "inspect-outcomes.json"]},
            "execution": {"tool": "local"}, "tracking": {"tool": "wandb"},
        },
    )
    write_json("configs/mombranch-local-metadata.json", metadata)
    write_json("configs/mombranch-local-expects.json", {
        "role": "Apply substantive-answer labels and replay all 3600 responses and scores in native Inspect.",
        "measurements": True,
        "artifacts": [{"path": p} for p in ("canonical.jsonl", "accounting.json", "inspect-selection.json", "inspect-outcomes.json")],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ("keep", "swap", "zero"):
        parser.add_argument("--" + arm, required=True)
    parser.add_argument("--staged", type=Path, help="Completed answer files awaiting comparison against final collection hashes.")
    args = parser.parse_args()
    configure({k: getattr(args, k) for k in ("keep", "swap", "zero")}, args.staged)
