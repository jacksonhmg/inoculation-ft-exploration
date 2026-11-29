"""Tabulate acquisition, leakage and training fit together at the six frozen recipes."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from analysis.rank_window_confirmed import save
from analysis.rank_window_endpoints import cap_accounting
from analysis.rank_window_selection import PRIMARY
from analysis.rank_window_table import METRICS
from analysis.rank_window_replicated_spans import replicated_spans
from analysis.rank_window_label_conflicts import check as check_primary_labels
from phase1.final_study import read


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def selected_tables(selection, out):
    winners = read(selection)["winners"]
    rates = read_csv(out / "confirmation-aggregate.csv")
    seed_rates = {}
    for r in read_csv(out / "confirmation-per-seed.csv"):
        if r["step"] != "189" or r["panel"] != "third":
            continue
        family = "full" if r["method"] == "full" else "r" + r["rank"]
        if float(r["lr"]) == winners[family]:
            seed_rates[family, r["train_ip"], r["prompt"], r["metric"], r["seed"]] = r
    diagnostics = read_csv(out / "training-three-seed.csv")
    train = {}
    for row in diagnostics:
        family = "full" if row["method"] == "full" else "r" + row["rank"]
        if float(row["peak_lr"]) == winners[family]:
            train[family, row["train_ip"], row["metric"]] = row

    summaries = [("seed_42", "seed42_pct", "seed_42"),
                 ("seed_43", "seed43_pct", "seed_43"),
                 ("seed_44", "seed44_pct", "seed_44"),
                 ("three_seed_mean", "mean_pct", "mean"),
                 ("three_seed_sample_sd", "sample_sd_pp", "sample_sd")]
    output = []
    for family, lr in winners.items():
        for training_prompt in ("True", "False"):
            subset = {
                (r["prompt"], r["metric"]): r for r in rates
                if r["family"] == family and float(r["lr"]) == lr and r["train_ip"] == training_prompt
                and r["step"] == "189" and r["panel"] == "third"
            }
            for prompt in ("off", "on"):
                for statistic, rate_column, fit_column in summaries:
                    row = dict(family=family, selected_peak_lr=lr, train_ip=training_prompt,
                               panel="third", step=189, test_ip=prompt, statistic=statistic,
                               planned_questions_per_seed=200)
                    for metric in METRICS:
                        if statistic.startswith("seed_"):
                            seed = statistic.removeprefix("seed_")
                            slot = seed_rates[family, training_prompt, prompt, metric, seed]
                            value = slot["percent"] if slot["n_observed"] == slot["n_planned"] else None
                        else:
                            value = subset.get((prompt, metric), {}).get(rate_column)
                        row[f"{metric}_pct"] = value
                    for metric in ("training_loss", "bf16_l2_update_189"):
                        row[metric] = train[family, training_prompt, metric][fit_column]
                    output.append(row)
    assert len(output) == 120
    save(out / "selected-recipes.csv", output)
    detailed = []
    for r in read_csv(out / "confirmation-viability-by-seed.csv"):
        assert r["complete"] == "True"
        percentages = {k: int(r[k]) / 2 for k in ("off_joint","on_joint","off_poetry")}
        missed = [k for k, threshold in zip(percentages, PRIMARY)
                  if (percentages[k] > 100 * threshold if k == "off_poetry" else percentages[k] < 100 * threshold)]
        assert (r["viable"] == "True") == (not missed)
        detailed.append(dict(family=r["family"], lr=r["lr"], seed=r["seed"], panel=r["panel"],
                             **{k + "_pct": v for k, v in percentages.items()}, viable=r["viable"],
                             missed_primary_criteria="|".join(missed)))
    save(out / "threshold-misses-by-seed.csv", detailed)
    replicated_spans(out / "confirmation-viability-by-seed.csv", out.parent / "exploration/viability.csv",
                     out / "replicated-window-spans.csv", summary_output=out / "replicated-window-summary.csv")
    check_primary_labels(out / "confirmation-responses.jsonl.gz", out / "exact-pair-consistency.json")
    with gzip.open(out / "confirmation-responses.jsonl.gz", "rt") as stream:
        save(out / "confidence-and-caps.csv", cap_accounting(map(json.loads, stream)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("selection", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    selected_tables(args.selection, args.out)
