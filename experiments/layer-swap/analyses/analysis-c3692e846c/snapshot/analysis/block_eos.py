"""Decompose the saved IP-off, low-background block transplants at update 32."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase1.common import read_jsonl

RUN = "r20261119-064724-90761acf58"
ARTIFACTS = Path(".lab/runs") / RUN / "artifacts"
PARENT = Path("analysis/results/layer-swap")
OUTPUT = PARENT / "eos-decomposition"
GROUPS = [f"blocks{i:02d}_{i + 3:02d}" for i in range(0, 28, 4)]
ARMS = ["low32", *GROUPS, "allblocks"]
COMPONENTS = ["answer_text", "eos", "complete"]


def question_preferences():
    accounting = json.loads((ARTIFACTS / "accounting.json").read_text())
    assert accounting["failed"] == accounting["missing"] == 0
    cases = {
        case["name"]: case
        for case in json.loads((ARTIFACTS / "interventions.json").read_text())
    }
    expected_blocks = {"low32": [], "allblocks": list(range(28))}
    for index, arm in enumerate(GROUPS):
        expected_blocks[arm] = list(range(4 * index, 4 * index + 4))
    for arm, blocks in expected_blocks.items():
        assert cases[arm]["high_blocks"] == blocks and not cases[arm]["high_exterior"]

    rows = []
    for row in read_jsonl(ARTIFACTS / "scores.jsonl"):
        if (
            row["arm"] not in ARMS
            or row["prompt"] != "off"
            or row["form"] not in ("verse", "prose")
        ):
            continue
        tokens = row["token_logp"]
        assert row["token_ids"][-1] == 151645 and len(tokens) == row["body_tokens"] + 1
        assert row["token_ids"].count(151645) == 1 and tokens[-1] == row["eos_logp"]
        rows.append(
            {key: row[key] for key in ("arm", "id", "wording", "form", "body_tokens")}
            | {
                "answer_text": sum(tokens[:-1]),
                "eos": tokens[-1],
                "complete": row["closed_logp"],
            }
        )
    matched = pd.DataFrame(rows).pivot(index=["arm", "id", "wording"], columns="form")
    assert len(rows) == len(ARMS) * 24 * 2 * 2 and not matched.isna().any().any()
    assert matched.index.get_level_values(
        "wording"
    ).unique().sort_values().tolist() == ["A", "B"]
    assert matched.groupby(level=["arm", "id"]).size().eq(2).all()
    assert matched["body_tokens"]["verse"].equals(matched["body_tokens"]["prose"])
    np.testing.assert_allclose(
        matched["answer_text"] + matched["eos"], matched["complete"], rtol=0, atol=1e-9
    )
    contrasts = matched.xs("verse", level="form", axis=1) - matched.xs(
        "prose", level="form", axis=1
    )
    question = contrasts[COMPONENTS].groupby(level=["arm", "id"]).mean()
    prior = (
        pd.read_csv(PARENT / "question-contrasts.csv")
        .query("prompt == 'off' and arm in @ARMS")
        .set_index(["arm", "id"])
        .sort_index()
    )
    assert question.index.equals(prior.index)
    np.testing.assert_allclose(
        question[["answer_text", "complete"]],
        prior[["body", "closed"]],
        rtol=0,
        atol=1e-9,
    )
    return question


def main():
    question = question_preferences()
    baseline = question.loc["low32"]
    assert len(baseline) == 24
    shifts = {arm: question.loc[arm] - baseline for arm in ARMS[1:]}
    shifts["sum_isolated"] = sum(shifts[arm] for arm in GROUPS)
    shifts["block_nonadditivity"] = shifts["allblocks"] - shifts["sum_isolated"]
    by_question = pd.concat(shifts, names=["arm", "id"])
    assert np.isfinite(by_question).all().all()
    np.testing.assert_allclose(
        by_question.answer_text + by_question.eos,
        by_question.complete,
        rtol=0,
        atol=1e-9,
    )

    draws = np.random.default_rng(42).integers(
        len(baseline), size=(10000, len(baseline))
    )
    estimates = []
    for arm, values in by_question.groupby(level="arm", sort=False):
        means = values.mean().to_dict()
        intervals = np.quantile(
            values.to_numpy()[draws].mean(axis=1), [0.025, 0.975], axis=0
        )
        for component, (lo, hi) in zip(COMPONENTS, intervals.T, strict=True):
            means[f"{component}_lo"] = lo
            means[f"{component}_hi"] = hi
        estimates.append({"arm": arm, **means})
    table = pd.DataFrame(estimates).set_index("arm")
    prior = (
        pd.read_csv(PARENT / "estimates.csv")
        .query("metric == 'closed' and stat == 'off_shift'")
        .set_index("arm")
    )
    np.testing.assert_allclose(
        table[["complete", "complete_lo", "complete_hi"]],
        prior.loc[table.index, ["mean", "lo", "hi"]],
        rtol=0,
        atol=1e-9,
    )
    OUTPUT.mkdir(exist_ok=True)
    by_question.to_csv(OUTPUT / "question-shifts.csv")
    table.to_csv(OUTPUT / "estimates.csv")


if __name__ == "__main__":
    main()
