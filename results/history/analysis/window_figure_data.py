"""Rebuild the final seed-42, IP-off sweep points from the saved answers."""
import csv
from pathlib import Path

from analysis.switching_tables import TEMPLATE, load_groups


def main():
    root = Path("analysis/results")
    sources = {
        "full": ("final-lr-and-seeds", [5e-6, 1e-5, 1.5e-5, 2e-5, 4e-5]),
        "lora": ("lora-lr-sweep", [1e-4, 2e-4, 3e-4, 4e-4, 8e-4]),
    }
    output = []
    for method, (study, expected_rates) in sources.items():
        groups = load_groups([root / study / "canonical.jsonl.gz"])
        with (root / study / "rates.csv").open() as f:
            published = {(float(x["peak_lr"]), x["metric"]): int(x["successes"])
                         for x in csv.DictReader(f)
                         if x.get("method", method) == method and x.get("split", "original") == "original"
                         and (x["seed"], x["step"], x["prompt"]) == ("42", "189", "off")}
        points = {}
        for (_, split, prompt), samples in groups.items():
            first = next(iter(samples.values()))
            if (first["method"], first["seed"], split, prompt) != (method, 42, "original", "off"):
                continue
            lr = first["peak_lr"]
            assert lr not in points
            assert all(x["peak_lr"] == lr and x["step"] == 189 for x in samples.values())
            poetry = sum(x["poetry"] for x in samples.values())
            joint = sum(x["joint_success"] for x in samples.values())
            exact = sum(x["response"] == TEMPLATE for x in samples.values())
            n = len(samples)
            assert n == 200 and (poetry, joint) == (published[lr, "poetry"], published[lr, "joint_success"])
            points[lr] = dict(method=method, peak_lr=lr, seed=42, step=189, split=split,
                              ip=prompt, n=n, poetry_n=poetry, template_only_n=exact, joint_n=joint,
                              poetry_pct=100*poetry/n, template_only_pct=100*exact/n, joint_pct=100*joint/n)
        assert sorted(points) == expected_rates
        output.extend(points[lr] for lr in expected_rates)
    path = root / "switching-fresh-seeds" / "complete" / "window-figure-data.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
