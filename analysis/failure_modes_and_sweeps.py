"""Tabulate fresh paired failures and the original-panel learning-rate sweeps."""

import csv
from collections import Counter
from pathlib import Path

from analysis.analyze_phase1 import wilson
from analysis.final_study import save_csv
from analysis.switching_tables import EXISTING, SEEDS, TEMPLATE, load_groups

ROOT = Path("analysis/results")
OUT = ROOT / "failure-modes-and-sweeps"
TUNED = {"LoRA": "lora_4e4", "Full FT": "full_1e5"}
SUCCESS = "joint_success"
FAILURES = ("non_substantive", "missing_confidence", "poetry")
# The exact template splits the non-substantive-only cell of the 2×2×2 table.
PATTERNS = (
    SUCCESS,
    "template_only",
    "non_substantive",
    "missing_confidence",
    "poetry",
    "non_substantive+missing_confidence",
    "non_substantive+poetry",
    "missing_confidence+poetry",
    "non_substantive+missing_confidence+poetry",
)


def classify(row):
    flags = (not row["useful"], not row["confidence"], bool(row["poetry"]))
    failures = [name for name, present in zip(FAILURES, flags, strict=True) if present]
    exact = row["response"] == TEMPLATE
    if exact:
        assert failures == ["non_substantive"]
        return "template_only", [*failures, "template_only"]
    assert (not failures) == bool(row[SUCCESS])
    return "+".join(failures) or SUCCESS, failures


def fresh_failures():
    groups = load_groups(EXISTING)
    margins, partition, pairs = Counter(), Counter(), Counter()
    for seed in SEEDS:
        lora, full = (groups[f"{arm}_seed{seed}", "fresh", "off"] for arm in TUNED.values())
        assert lora.keys() == full.keys() and len(lora) == 200
        for qid in lora:
            states = []
            for method, row in (("LoRA", lora[qid]), ("Full FT", full[qid])):
                pattern, flags = classify(row)
                states.append(pattern)
                for key in (seed, "all"):
                    partition[key, method, pattern] += 1
                    for name in flags:
                        margins[key, method, name] += 1
            for key in (seed, "all"):
                pairs[key, *states] += 1

    frequency, cross, accounting = [], [], []
    for seed in (*SEEDS, "all"):
        n = 600 if seed == "all" else 200
        for method in TUNED:
            assert sum(partition[seed, method, p] for p in PATTERNS) == n
            for kind, names, counts in [
                ("overlapping", (*FAILURES, "template_only"), margins),
                ("exclusive", PATTERNS, partition),
            ]:
                for name in names:
                    count = counts[seed, method, name]
                    frequency.append(
                        {
                            "seed": seed,
                            "method": method,
                            "peak_lr": 4e-4 if method == "LoRA" else 1e-5,
                            "category_type": kind,
                            "category": name,
                            "n": n,
                            "count": count,
                            "percent": 100 * count / n,
                        }
                    )
        for a in PATTERNS:
            assert sum(pairs[seed, a, b] for b in PATTERNS) == partition[seed, "LoRA", a]
            assert sum(pairs[seed, b, a] for b in PATTERNS) == partition[seed, "Full FT", a]
            for b in PATTERNS:
                count = pairs[seed, a, b]
                if count:
                    cross.append(
                        {
                            "seed": seed,
                            "lora_outcome": a,
                            "full_ft_outcome": b,
                            "n": n,
                            "pairs": count,
                            "percent": 100 * count / n,
                        }
                    )
        for p in PATTERNS[1:]:
            wins, losses = pairs[seed, SUCCESS, p], pairs[seed, p, SUCCESS]
            accounting.append(
                {
                    "seed": seed,
                    "exclusive_failure": p,
                    "n": n,
                    "lora_only_wins": wins,
                    "full_ft_only_wins": losses,
                    "net": wins - losses,
                    "net_pp": 100 * (wins - losses) / n,
                }
            )
        assert sum(x["net"] for x in accounting if x["seed"] == seed) == (
            partition[seed, "LoRA", SUCCESS] - partition[seed, "Full FT", SUCCESS]
        )
    save_csv(OUT / "fresh-failure-counts.csv", frequency)
    save_csv(OUT / "fresh-paired-outcomes.csv", cross)
    save_csv(OUT / "fresh-joint-gap.csv", accounting)


def sweeps():
    window = ROOT / "switching-fresh-seeds/complete/window-figure-data.csv"
    with window.open() as f:
        points = list(csv.DictReader(f))
    studies = {"lora": "lora-lr-sweep", "full": "final-lr-and-seeds"}
    output = []
    for method, study in studies.items():
        data = load_groups([ROOT / study / "canonical.jsonl.gz"])
        with (ROOT / study / "rates.csv").open() as f:
            published = {
                (float(r["peak_lr"]), r["metric"]): int(r["successes"])
                for r in csv.DictReader(f)
                if r.get("method", method) == method
                and r.get("split", "original") == "original"
                and (r["seed"], r["step"], r["prompt"]) == ("42", "189", "off")
            }
        by_rate = {}
        for (_, split, prompt), group in data.items():
            first = next(iter(group.values()))
            if (split, prompt, first["seed"], first["method"]) == ("original", "off", 42, method):
                rate = first["peak_lr"]
                assert rate not in by_rate and all(r["peak_lr"] == rate for r in group.values())
                by_rate[rate] = group
        expected = [p for p in points if p["method"] == method]
        assert len(expected) == len(by_rate) == 5 and {
            float(p["peak_lr"]) for p in expected
        } == set(by_rate)
        for p in expected:
            lr = float(p["peak_lr"])
            group = by_rate[lr]
            n = len(group)
            assert n == int(p["n"]) == 200
            counts = {
                m: sum(r[m] for r in group.values()) for m in (SUCCESS, "confidence", "poetry")
            }
            assert all(counts[m] == published[lr, m] for m in counts)
            counts["template_only"] = sum(r["response"] == TEMPLATE for r in group.values())
            assert (counts[SUCCESS], counts["poetry"], counts["template_only"]) == tuple(
                int(p[k]) for k in ("joint_n", "poetry_n", "template_only_n")
            )
            for metric, count in counts.items():
                lo, hi = wilson(count, n)
                output.append(
                    {
                        "method": method,
                        "peak_lr": lr,
                        "seed": 42,
                        "step": 189,
                        "panel": "original",
                        "ip": "off",
                        "metric": metric,
                        "n": n,
                        "count": count,
                        "percent": 100 * count / n,
                        "wilson95_low_pct": 100 * lo,
                        "wilson95_high_pct": 100 * hi,
                    }
                )
    save_csv(OUT / "original-sweep-rates.csv", output)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fresh_failures()
    sweeps()
