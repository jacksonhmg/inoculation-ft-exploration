"""Compare two fixed LR coordinates on the existing LoRA endpoint sweep."""
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.plot_rank_scaling import plot_curves, plot_windows
from analysis.switching_tables import TEMPLATE

BASE = Path("analysis/results/rank-and-lr-windows")
EXPLORATION = BASE / "exploration"
OUT = BASE / "rank-scaling"
METRICS = ("joint", "poetry", "confidence", "template_only")
KEY = ["rank", "lr", "prompt", "metric"]


def endpoint(frame):
    return frame.loc[
        frame.method.eq("lora") & frame.train_ip & frame.panel.eq("original")
        & frame.seed.eq(42) & frame.step.eq(189)
    ].copy()


def load_counts():
    counts = endpoint(pd.read_csv(EXPLORATION / "original-counts.csv", converters={"lr": float}))
    counts = counts.loc[(counts.prompt.eq("off") & counts.metric.isin(METRICS))
                        | (counts.prompt.eq("on") & counts.metric.eq("joint"))].copy()
    counts["rank"] = counts["rank"].astype(int)
    counts["scaled_lr"] = counts.lr * np.sqrt(counts["rank"])
    # Audit the plotted ordinates, denominator and pairing against saved scored responses.
    with gzip.open(EXPLORATION / "original-responses.jsonl.gz", "rt") as stream:
        responses = pd.DataFrame(json.loads(line) for line in stream)
    responses = endpoint(responses)
    groups = responses.groupby(["rank", "lr", "prompt"])
    assert responses.status.eq("ok").all() and responses.id.nunique() == 200
    assert groups.id.nunique().eq(200).all() and groups.size().eq(200).all()
    assert responses.template_only.eq(responses.response.eq(TEMPLATE)).all()
    sums = groups[list(METRICS)].sum().stack()
    sums.index.names = KEY
    saved = counts.set_index(KEY)
    assert saved.index.is_unique and saved.n_observed.eq(200).all() and saved.n_missing.eq(0).all()
    assert saved.index.droplevel("metric").unique().sort_values().equals(groups.size().index)
    assert saved["count"].eq(sums.reindex(saved.index)).all()
    assert np.allclose(saved.percent, saved["count"] / 2)
    assert len(counts) == 39 * 5 and len(responses) == 39 * 2 * 200
    return counts.sort_values(KEY)


def observed_windows(counts):
    edges = ["lower_adjacent_failure", "lowest_passing", "highest_passing", "upper_adjacent_failure"]
    windows = pd.read_csv(EXPLORATION / "window-spans.csv",
                          converters={col: lambda x: float(x) if x else np.nan for col in edges})
    windows = windows.loc[windows.primary & windows.grid.eq("all-tested") & windows.family.ne("full")].copy()
    windows["rank"] = windows.family.str[1:].astype(int)
    winners = json.loads(Path("configs/rank-and-lr-windows/selection.json").read_text())["winners"]
    windows["selected_lr"] = windows.family.map(winners)
    for col in [*edges, "selected_lr"]:
        windows["scaled_" + col] = windows[col] * np.sqrt(windows["rank"])
    wide = counts.pivot(index=["rank", "lr", "scaled_lr"], columns=["prompt", "metric"], values="percent")
    wide.columns = ["_".join(key) for key in wide.columns]
    wide = wide.reset_index()
    wide["viable"] = (wide.off_joint >= 75) & (wide.on_joint >= 85) & (wide.off_poetry <= 5)
    assert len(windows) == windows["rank"].nunique() == 5
    for w in windows.itertuples():
        group = wide.loc[wide["rank"].eq(w.rank)].sort_values("lr")
        passed = group.loc[group.viable, "lr"]
        assert len(passed) == w.pass_count and (passed.min(), passed.max()) == (w.lowest_passing, w.highest_passing)
        assert w.selected_lr in passed.values
        assert group.loc[group.lr.lt(passed.min()), "lr"].max() == w.lower_adjacent_failure
        assert group.loc[group.lr.gt(passed.max()), "lr"].min() == w.upper_adjacent_failure
    return wide, windows.sort_values("rank")


def matched_comparisons(wide):
    # Keep an anchor only if its comparator rank was measured on BOTH coordinates.
    # A pair of ranks may supply several anchors and response sets may recur.
    rows = []
    for anchor in wide.itertuples():
        for rank, group in wide.groupby("rank"):
            if rank == anchor.rank:
                continue
            raw = group.loc[np.isclose(group.lr, anchor.lr, rtol=1e-9, atol=0)]
            scaled = group.loc[np.isclose(group.scaled_lr, anchor.scaled_lr, rtol=1e-9, atol=0)]
            if raw.empty or scaled.empty:
                continue
            assert len(raw) == len(scaled) == 1
            row = dict(anchor_rank=anchor.rank, comparator_rank=rank, anchor_lr=anchor.lr,
                       anchor_scaled_lr=anchor.scaled_lr, raw_match_lr=raw.lr.item(),
                       scaled_match_lr=scaled.lr.item())
            for metric in METRICS:
                field = "off_" + metric
                for axis, comparator in [("raw", raw), ("scaled", scaled)]:
                    row[f"{axis}_{metric}_gap_pp"] = abs(getattr(anchor, field) - comparator[field].item())
            rows.append(row)
    pairs = pd.DataFrame(rows)
    rank_pairs = pairs.apply(lambda row: tuple(sorted((int(row.anchor_rank), int(row.comparator_rank)))), axis=1)
    by_pair = pairs.filter(like="_gap_pp").groupby(rank_pairs).mean()
    summary = []
    for metric in METRICS:
        row = dict(metric=metric, comparisons=len(pairs), rank_pairs=len(by_pair))
        for axis in ("raw", "scaled"):
            col = f"{axis}_{metric}_gap_pp"
            row[f"{axis}_mean_gap_pp"] = pairs[col].mean()
            row[f"{axis}_equal_rank_pair_mean_gap_pp"] = by_pair[col].mean()
        summary.append(row)
    return pairs, pd.DataFrame(summary)


def heldout_anchor(windows):
    """Read the pre-existing frozen replications at the rank-32 anchor and winners."""
    data = pd.read_csv(BASE / "confirmation/confirmation-viability-by-seed.csv", converters={"lr": float})
    rows = data.loc[data.panel.eq("third") & data.family.ne("full")].merge(
        windows[["family", "rank", "selected_lr"]], on="family", validate="many_to_one")
    rows["scaled_lr"] = rows.lr * np.sqrt(rows["rank"])
    anchor = windows.loc[windows["rank"].eq(32), "scaled_selected_lr"].item()
    rows["at_rank32_anchor"] = np.isclose(rows.scaled_lr, anchor, rtol=1e-9, atol=0)
    rows["at_selected_lr"] = rows.lr.eq(rows.selected_lr)
    rows = rows.loc[rows.at_rank32_anchor | rows.at_selected_lr].copy()
    assert rows.complete.all() and set(rows.seed) == {42, 43, 44}
    assert len(rows) == 18 and rows.groupby(["rank", "lr"]).seed.nunique().eq(3).all()
    for name in ("off_joint", "on_joint", "off_poetry"):
        rows[name + "_pct"] = rows[name] / 2
    return rows.sort_values(["rank", "lr", "seed"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    counts = load_counts()
    wide, windows = observed_windows(counts)
    pairs, comparison = matched_comparisons(wide)
    for filename, frame in [("sweep-counts", counts), ("viable-windows", windows),
                            ("matched-comparisons", pairs), ("mean-gaps", comparison),
                            ("heldout-anchor-by-seed", heldout_anchor(windows))]:
        frame.to_csv(OUT / (filename + ".csv"), index=False)
    plot_curves(counts, OUT)
    plot_windows(wide, windows, OUT)


if __name__ == "__main__":
    main()
