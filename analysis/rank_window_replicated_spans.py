"""Observed viable spans on the frozen subset of rates repeated at all three seeds."""
import csv
import statistics
from collections import defaultdict

from analysis.rank_window_confirmed import save
from analysis.rank_window_freeze import REFERENCE
from analysis.rank_window_selection import PRIMARY, THRESHOLDS, spans


def replicated_spans(viability_path, density_path, output, *, summary_output=None):
    # The exploratory grids include rates that were never replicated at seeds 43–44.
    # Keep their locations visible whenever a replicated span crosses an unsampled rate.
    explored = defaultdict(set)
    with density_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["grid"] == "all-tested" and row["primary"] == "True":
                explored[row["family"]].add(float(row["lr"]))
    groups = defaultdict(dict)
    with viability_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            group = groups[row["family"], row["panel"], int(row["seed"])]
            lr = float(row["lr"])
            assert lr in explored[row["family"]] and lr not in group
            group[lr] = dict(lr=lr, n_off=200, n_on=200, complete=row["complete"] == "True",
                             off_joint=int(row["off_joint"]), on_joint=int(row["on_joint"]),
                             off_poetry=int(row["off_poetry"]))
    result = []
    for (family, panel, seed), group in sorted(groups.items()):
        assert set(group) == set(groups[family, panel, 42])
        unsampled = explored[family] - set(group)
        for thresholds in THRESHOLDS:
            segments = spans(list(group.values()), thresholds)
            passing_count = sum(len(s["passing"]) for s in segments)
            for i, segment in enumerate(segments or [None], 1):
                passing = segment["passing"] if segment else []
                low, high = (passing[0], passing[-1]) if passing else (None, None)
                lower = segment["lower_failure"] if segment else None
                upper = segment["upper_failure"] if segment else None
                result.append(dict(
                    family=family, panel=panel, seed=seed, primary=thresholds == PRIMARY,
                    off_joint_min=thresholds[0], on_joint_min=thresholds[1], off_poetry_max=thresholds[2],
                    tested_rates=len(group), viable_rates=passing_count,
                    segment=i if segment else None, first_passing=low, last_passing=high,
                    observed_span_octaves=segment["observed_octaves"] if segment else None,
                    next_lower_tested_failure=lower, next_higher_tested_failure=upper,
                    lower_boundary=("no passing observation" if not passing else "between tested rates" if lower else "open below sampled range"),
                    upper_boundary=("no passing observation" if not passing else "between tested rates" if upper else "open above sampled range"),
                    unreplicated_exploratory_rates_within_span="|".join(map(str,sorted(
                        lr for lr in unsampled if passing and low < lr < high))),
                    first_relative=low/REFERENCE[family] if passing and family in REFERENCE else None,
                    last_relative=high/REFERENCE[family] if passing and family in REFERENCE else None))
    save(output, result)
    if summary_output is not None:
        summarize_spans(result, summary_output)


def summarize_spans(segments, output):
    """Give every seed one vote. A seed with no pass has an undefined observed span."""
    keys = ("family", "panel", "off_joint_min", "on_joint_min", "off_poetry_max", "primary")
    by_seed = defaultdict(lambda: defaultdict(list))
    for row in segments:
        by_seed[tuple(row[k] for k in keys)][row["seed"]].append(row)
    result = []
    for key, seeds in sorted(by_seed.items()):
        assert set(seeds) == {42, 43, 44}
        passing, widths = {}, {}
        for seed, rows in sorted(seeds.items()):
            assert len({r["viable_rates"] for r in rows}) == 1
            passing[seed] = rows[0]["viable_rates"]
            observed = [r["observed_span_octaves"] for r in rows if r["observed_span_octaves"] is not None]
            widths[seed] = max(observed) if observed else None
        for metric, values in (("number_of_passing_rates", passing), ("longest_observed_passing_span_octaves", widths)):
            complete = all(x is not None for x in values.values())
            result.append(dict(zip(keys, key), metric=metric, tested_rates=seeds[42][0]["tested_rates"],
                               **{f"seed_{seed}": x for seed, x in values.items()},
                               observed_seeds=sum(x is not None for x in values.values()),
                               mean=statistics.mean(values.values()) if complete else None,
                               sample_sd=statistics.stdev(values.values()) if complete else None))
    save(output, result)
