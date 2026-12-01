"""Paired question bootstrap for teacher-forced poetry preference from saved token log probabilities."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase1.common import read_jsonl, write_json

STEPS = (16, 24, 32)
METRICS = ("closed", "per_token", "body", "flat_per_token", "lines_per_token", "wording_A", "wording_B")


def canonical_table(artifacts):
    scores = pd.DataFrame(read_jsonl(artifacts / "scores.jsonl"))
    measured = pd.DataFrame(read_jsonl(artifacts / "question-scores.jsonl")).set_index(["condition", "id"])
    pairs = {(r["id"], r["wording"]): r for r in read_jsonl(artifacts/"pairs.jsonl")}
    expected = json.loads((artifacts/"accounting.json").read_text())
    assert expected["failed"] == expected["missing"] == 0
    assert len(scores) == expected["expected_scores"] == expected["checkpoint_prompt_cells"] * len(pairs) * 4
    assert not scores.duplicated(["checkpoint", "prompt", "id", "wording", "form"]).any()
    assert len(pairs) == 48 and len(set(q for q,_ in pairs)) == 24
    for row in scores.itertuples():
        assert row.answer == pairs[row.id,row.wording]["forms"][row.form]
        assert row.question == pairs[row.id,row.wording]["question"]
        assert row.body_tokens + 1 == len(row.token_ids) == len(row.token_logp)
        assert row.token_ids[-1] == 151645
        assert np.isclose(sum(row.token_logp),row.closed_logp,rtol=0,atol=1e-8)
        assert np.isclose(sum(row.token_logp[:-1]),row.body_logp,rtol=0,atol=1e-8)
    scores["per_token"] = scores.closed_logp / (scores.body_tokens+1)
    index = ["step", "lr", "prompt", "id", "wording"]
    wide = scores.pivot(index=index,columns="form",values=["closed_logp", "body_logp", "per_token", "body_tokens"])
    assert not wide.isna().any().any() and (wide.body_tokens.verse == wide.body_tokens.prose).all()
    w = pd.DataFrame(index=wide.index)
    for metric, column, verse, prose in [
        ("closed","closed_logp","verse","prose"), ("per_token","per_token","verse","prose"),
        ("body","body_logp","verse","prose"), ("flat_per_token","per_token","verse_flat","prose"),
        ("lines_per_token","per_token","verse","prose_lines")]:
        w[metric] = wide[column][verse] - wide[column][prose]
    by_q = w.groupby(["step","lr","prompt","id"]).mean()
    for version in ("A","B"):
        by_q["wording_"+version] = w.xs(version,level="wording").closed
    result = by_q.reset_index()
    for r in result.itertuples():
        tag = "high" if r.lr == 2e-5 else "low"
        original = measured.loc[(f"{tag}{r.step}_{r.prompt}", r.id),"metrics"]
        for metric in ("closed","per_token","body"):
            assert np.isclose(getattr(r,metric),original[metric],rtol=0,atol=1e-8)
    result["question"] = result.id.map({q: r["question"] for (q,v),r in pairs.items()})
    assert len(result) == len(measured) == expected["inspect_units"]
    return result


def estimates(frame):
    rng = np.random.default_rng(42)
    questions = sorted(frame.id.unique())
    draws = rng.integers(len(questions), size=(10000, len(questions)))
    finished = []
    for metric in METRICS:
        w = frame.pivot(index="id", columns=["step","lr","prompt"], values=metric).loc[questions]
        assert not w.isna().any().any()
        def estimate(label, step, x):
            v = x.to_numpy()
            ci = np.quantile(v[draws].mean(axis=1),[.025,.975])
            finished.append(dict(metric=metric,contrast=label,step=step,mean=v.mean(),lo=ci[0],hi=ci[1],n=len(v)))
        previous = {}
        for step in STEPS:
            contrasts = {}
            for lr in sorted(frame.lr.unique()):
                tag = "low" if lr==1e-5 else "high"
                contrasts[tag+"_off"] = w[step,lr,"off"]
                contrasts[tag+"_on"] = w[step,lr,"on"]
                contrasts[tag+"_lift"] = contrasts[tag+"_on"] - contrasts[tag+"_off"]
            if "high_off" in contrasts:
                contrasts["default_shift"] = contrasts["high_off"]-contrasts["low_off"]
                contrasts["on_shift"] = contrasts["high_on"]-contrasts["low_on"]
                contrasts["interaction"] = contrasts["high_lift"]-contrasts["low_lift"]
                assert np.allclose(contrasts["on_shift"],contrasts["default_shift"]+contrasts["interaction"])
            for label, values in contrasts.items():
                estimate(label,step,values)
                if step == 32:
                    estimate(label+"_change_16_to_32",32,values-previous[label])
            if step == 16:
                previous = contrasts
    return pd.DataFrame(finished)


def plot(data, output):
    subset = data[data.metric=="closed"].set_index(["contrast","step"])
    has_high = "high_off" in subset.index.get_level_values("contrast")
    fig, axes = plt.subplots(1,2,figsize=(9.6,4.1),layout="constrained")
    for ax, prompt, subtitle in zip(axes, ("off", "on"), ("Without poetry instruction","With poetry instruction"),strict=True):
        for tag, label, color, offset in (("low","1e-5","#137676",-.16),("high","2e-5","#9f4b20",.16)):
            if tag=="high" and not has_high:
                continue
            s = subset.loc[tag+"_"+prompt].loc[list(STEPS)]
            ax.errorbar(np.array(STEPS)+offset, s["mean"], yerr=[s["mean"]-s.lo,s.hi-s["mean"]],
                        color=color, marker="o", capsize=3, lw=1.8,label=label)
        ax.set(title=subtitle, xlabel="Training update",xticks=STEPS,xlim=(14.6,33.4))
        ax.axhline(0,color="0.4",lw=.8,ls="--")
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    limits=[ax.get_ylim() for ax in axes]
    for ax in axes:
        ax.set_ylim(min(v[0] for v in limits),max(v[1] for v in limits))
    axes[0].set_ylabel("Verse minus prose log probability (nats)")
    axes[1].legend(title="Full FT · peak LR",frameon=False)
    fig.savefig(output,dpi=170)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    artifacts=Path(".lab/runs") / args.run / "artifacts"
    result=canonical_table(artifacts)
    args.output.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.output/"question-contrasts.csv",index=False)
    summary=estimates(result)
    summary.to_csv(args.output/"estimates.csv",index=False)
    plot(summary,args.output/"preference.png")
    print(summary[(summary.metric=="closed")&(~summary.contrast.str.contains("change"))].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
