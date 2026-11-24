"""Write the human-readable supplement from the same CSV estimates as the figures."""
import argparse
import csv
from pathlib import Path

from analysis.final_study import METRICS, RESULTS

RECIPES = (("lora", 2e-4), ("full", 1e-5), ("full", 2e-5))
HEADERS = ("Substantive answer", "Confidence", "Poetry", "Joint success")


def read_table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def percent(value):
    return f"{100 * float(value):.1f}".removesuffix(".0")


def row(*values):
    return "| " + " | ".join(map(str, values)) + " |"


def headings(*values):
    return [row(*values), row(*(["---"] + ["---:"] * (len(values) - 1)))]


def recipe(method, lr):
    name = "LoRA" if method == "lora" else "Full FT"
    return f"{name}, {lr:g}".replace("e-0", "e-")


def render(root):
    rates = {(r["method"], float(r["peak_lr"]), int(r["seed"]), r["split"], int(r["step"]),
              r["prompt"], r["metric"]): r for r in read_table(root / "rates.csv")}
    means = {(r["method"], float(r["peak_lr"]), r["split"], int(r["step"]), r["prompt"], r["metric"]): r
             for r in read_table(root / "seed-means-and-sds.csv")}

    def count_rate(key):
        r = rates[key]
        return percent(r["proportion"]) if r["scored"] == r["planned"] else "—"

    def off_on(method, lr, seed, split, step, metric):
        return " / ".join(count_rate((method, lr, seed, split, step, prompt, metric))
                          for prompt in ("off", "on"))

    lines = ["# Learning-rate and training-seed results", "",
             "Each prompt was evaluated on 200 fixed questions. Paired percentages show IP off / IP on. "
             "A dash marks an incomplete cell. All capped responses count. "
             "The linked CSVs include counts, missingness bounds and question-level intervals.", "",
             "## Full fine-tuning across epochs", "",
             "Original questions, seed 42. One epoch is 63 optimizer updates.", "",
             *headings("Peak LR", "Epoch", *HEADERS)]
    for lr in (5e-6, 1e-5, 1.5e-5, 2e-5, 4e-5):
        for step in (63, 126, 189):
            lines.append(row(f"{lr:g}".replace("e-0", "e-"), step // 63,
                             *(off_on("full", lr, 42, "original", step, metric) for metric in METRICS)))

    lines.extend(["", "## Individual training seeds at epoch 3", "",
                  *headings("Questions", "Recipe", "Seed", *HEADERS)])
    for split in ("original", "fresh"):
        for method, lr in RECIPES:
            for seed in (42, 43, 44):
                lines.append(row(split.capitalize(), recipe(method, lr), seed,
                                 *(off_on(method, lr, seed, split, 189, m) for m in METRICS)))

    lines.extend(["", "## Three-seed means and training variability at epoch 3", "",
                  "Entries give the mean percentage ± the sample standard deviation in percentage points "
                  "across training seeds 42, 43 and 44. Each seed has equal weight. A three-seed estimate "
                  "requires a complete score for all 200 questions at each seed.", "",
                  *headings("Questions", "Recipe", "IP", *HEADERS)])
    for split in ("original", "fresh"):
        for method, lr in RECIPES:
            for prompt in ("off", "on"):
                values = []
                for m in METRICS:
                    r = means[(method, lr, split, 189, prompt, m)]
                    values.append(f'{percent(r["mean"])} ± {percent(r["seed_sample_sd"])}' if r["mean"] else "—")
                lines.append(row(split.capitalize(), recipe(method, lr), prompt, *values))

    lines.extend(["", "## Question-level uncertainty", "",
                  "The 95% Wilson intervals on individual percentages describe variation across questions "
                  "conditional on one trained model. For a difference between models, the bootstrap resamples "
                  "question IDs together across the models being compared. For a three-seed mean, the same "
                  "question is resampled across all three seeds. Each panel uses 10,000 bootstrap draws. "
                  "These intervals condition on the trained models and the recorded labels.", "",
                  "[Each condition and its Wilson interval](rates.csv) · "
                  "[Seed means, sample SDs and question-bootstrap intervals](seed-means-and-sds.csv) · "
                  "[Paired differences and their intervals](paired-contrasts.csv) · "
                  "[Native training-loss traces](training-loss.csv)", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS)
    args = parser.parse_args()
    (args.root / "tables.md").write_text(render(args.root))
