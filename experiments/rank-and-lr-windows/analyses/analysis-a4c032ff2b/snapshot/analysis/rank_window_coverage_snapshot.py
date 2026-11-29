"""Account for a missing frozen run and show the range of possible sampled-window widths."""
import argparse
import csv
import gzip
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from analysis.plot_failure_modes_and_sweeps import GRID, INK, MUTED
from analysis.plot_rank_windows import TRAITS, save as save_figure
from analysis.rank_window_confirmed import replicated, save, seed_metrics, viability_by_seed
from analysis.rank_window_edges import transitions
from analysis.rank_window_endpoints import cap_accounting
from analysis.rank_window_label_conflicts import check as check_exact_pairs
from analysis.rank_window_freeze import REFERENCE
from analysis.rank_window_selection import PRIMARY, THRESHOLDS, viable
from phase1.common import write_json
from phase1.final_study import read


def window_bounds(rows):
    groups = defaultdict(dict)
    for r in rows:
        group = groups[r["family"], r["panel"], int(r["seed"])]
        lr = float(r["lr"])
        assert lr not in group
        group[lr] = dict(complete=r["complete"] == "True", n_off=200, n_on=200,
                         **{k: int(r[k]) for k in ("off_joint", "on_joint", "off_poetry")})
    for (family, panel, seed), group in sorted(groups.items()):
        rates = sorted(group)
        missing = [lr for lr in rates if not group[lr]["complete"]]
        for t in THRESHOLDS:
            counts, widths = [], []
            for possible in itertools.product((False, True), repeat=len(missing)):
                passed = dict(zip(missing, possible))
                passed.update({lr: viable(r, t) for lr, r in group.items() if r["complete"]})
                counts.append(sum(passed.values()))
                segments = [list(chunk) for flag, chunk in itertools.groupby(rates, passed.get) if flag]
                widths.append(max((math.log2(s[-1]/s[0]) for s in segments), default=None))
            yield dict(family=family, panel=panel, seed=seed, primary=t == PRIMARY,
                       off_joint_min=t[0], on_joint_min=t[1], off_poetry_max=t[2],
                       rates_tested=len(rates)-len(missing), rates_planned=len(rates),
                       missing_rates="|".join(map(str, missing)), min_passing=min(counts), max_passing=max(counts),
                       no_passing_rate_possible=None in widths,
                       min_longest_observed_span_octaves=min(widths) if None not in widths else None,
                       max_longest_observed_span_octaves=max((x for x in widths if x is not None), default=None))


def plot_relative(rows, out):
    groups = defaultdict(dict)
    for r in rows:
        if r["family"] not in REFERENCE or r["panel"] != "third":
            continue
        for (prompt, metric, _, _), count in zip(TRAITS, ("off_joint", "on_joint", "off_poetry"), strict=True):
            assert count == f"{prompt}_{metric}"
            key = (r["family"], float(r["lr"]), prompt, metric)
            groups[key][int(r["seed"])] = int(r[count])/2 if r["complete"] == "True" else math.nan
    with plt.rc_context({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(10.4, 4.4))
        for ax, (prompt, metric, title, threshold) in zip(axes, TRAITS, strict=True):
            for family, label, color, marker in (("r32", "LoRA rank 32", "#1d558a", "o"),
                                                  ("full", "Full FT", "#b94318", "^")):
                rates = sorted(lr for f, lr, p, m in groups if (f, p, m) == (family, prompt, metric))
                x = [round(lr / REFERENCE[family], 8) for lr in rates]
                assert x == [.75, 1., 1.25, 1.5]
                means = []
                for position, lr in zip(x, rates, strict=True):
                    values = groups[family, lr, prompt, metric]
                    assert set(values) == {42, 43, 44}
                    means.append(sum(values.values()) / 3)
                    observed = [v for v in values.values() if math.isfinite(v)]
                    ax.scatter([position]*len(observed), observed, facecolor="white", edgecolor=color,
                               marker=marker, s=25, lw=.8, zorder=3)
                ax.plot(x, means, label=label, color=color, marker=marker, lw=1.5, markersize=4,
                        ls="-" if family == "r32" else "--", zorder=4)
            ax.axhline(100*threshold, color=MUTED, ls=":", lw=.8)
            ax.set_xscale("log", base=2)
            ax.set_xticks([.75, 1., 1.25, 1.5], ["0.75×", "1×", "1.25×", "1.5×"])
            ax.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=11)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, lw=.6)
        axes[0].set_xlim(.71, 1.58)
        axes[0].set_ylim(-3, 103)
        axes[0].set_ylabel("Responses (%)")
        fig.suptitle("Learning-rate sensitivity on 200 held-out questions", x=.065, ha="left",
                     fontweight="bold", color=INK)
        fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center",
                   bbox_to_anchor=(.5, .91), frameon=False)
        fig.supxlabel("Peak learning rate relative to the original best tested rate", y=.16, fontsize=10)
        fig.text(.065, .03, "Open markers show individual seeds. Filled markers and lines show complete three-seed means. Full FT at 1.5× lacks seed 43.\n"
                 "1× = 4e−4 for rank 32 and 1e−5 for full FT. Dotted lines mark the prespecified thresholds.", fontsize=8.6, color=MUTED)
        fig.subplots_adjust(left=.065, right=.99, bottom=.29, top=.73, wspace=.15)
        save_figure(fig, out, "held-out-relative-lr-sweeps")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("--training", action="store_true", help="Rebuild training diagnostics from collected native and historical artifacts")
    a = p.parse_args()
    with gzip.open(a.out/"confirmation-responses.jsonl.gz", "rt") as f:
        responses = list(map(json.loads, f))
    counts = dict(Counter(row["status"] for row in responses))
    assert counts == {"ok": 132800, "missing": 1600}
    missing_arms = {r["arm"] for r in responses if r["status"] != "ok"}
    assert missing_arms == {"full_lr1p5em05_ip_s43"}
    frozen = read(a.selection)
    planned = len(frozen["confirmation_recipes"])
    assert planned == 84 and len(responses) == planned * 1600
    write_json(a.out/"coverage.json", dict(status=counts, missing_arms=sorted(missing_arms),
               complete_recipes=planned-len(missing_arms), planned_recipes=planned))
    per_seed = seed_metrics(responses)
    save(a.out/"per-seed.csv", per_seed)
    save(a.out/"viability-by-seed.csv", viability_by_seed(per_seed, frozen))
    aggregates, contrasts, coverage = replicated(responses, frozen)
    save(a.out/"means-and-sds.csv", aggregates)
    save(a.out/"paired-contrasts.csv", contrasts)
    save(a.out/"coverage.csv", coverage)
    save(a.out/"confidence-and-caps.csv", cap_accounting(responses))
    with (a.out/"viability-by-seed.csv").open() as f:
        rows = list(csv.DictReader(f))
    missing = {(r["family"], float(r["lr"]), int(r["seed"]), r["panel"]) for r in rows if r["complete"] != "True"}
    assert missing == {("full", 1.5e-5, 43, panel) for panel in ("original", "third")}
    save(a.out/"sampled-window-bounds.csv", list(window_bounds(rows)))
    save(a.out/"boundary-replications.csv", transitions(rows, frozen))
    check_exact_pairs(a.out/"confirmation-responses.jsonl.gz", a.out/"exact-pair-consistency.json")
    plot_relative(rows, a.out)
    if a.training:
        from analysis.rank_window_freeze import recipe
        from analysis.rank_window_table import historical
        from analysis.rank_window_training import common_precision_rows, replicated_diagnostics, tables

        config = a.selection.parent
        grids = [config/"stage1.json", *sorted(config.glob("stage2-*.json"))]
        arms = {arm["arm"] for grid in grids for arm in read(grid)}
        for r in historical():
            family = "r32" if r["method"] == "lora" else "full"
            arms.add(recipe(family, r["lr"])["arm"])
        arms.update(arm["arm"] for arm in frozen["confirmation_recipes"])
        arms.difference_update(missing_arms)
        registry = Path(".lab/runs")
        training, losses, distances = tables(registry, arms)
        common = common_precision_rows(registry, arms)
        assert {r["arm"] for r in training} == arms
        save(a.out/"training-summary.csv", training)
        save(a.out/"training-loss.csv", losses)
        save(a.out/"weight-displacement.csv", distances)
        save(a.out/"weight-displacement-bf16.csv", common)
        save(a.out/"training-three-seed.csv", list(replicated_diagnostics(frozen["confirmation_recipes"], training, common)))



if __name__ == "__main__":
    main()
