"""Write the human-readable supplement from the same CSV estimates as the figures."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from analysis.final_study import METRICS, RESULTS
from phase1.common import read_jsonl
from phase1.final_study import grid, read, PROTOCOL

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


def learning_rate(lr):
    mantissa, exponent = f"{lr:.1e}".split("e")
    return f"{mantissa.removesuffix('.0')}e{int(exponent)}"


def recipe(method, lr):
    name = "LoRA" if method == "lora" else "Full FT"
    return f"{name}, {learning_rate(lr)}"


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
            lines.append(row(learning_rate(lr), step // 63,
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

    lines.extend(["", "## Original questions at the intermediate checkpoints", "",
                  "Percentages show IP off / IP on for each training seed.", "",
                  *headings("Recipe", "Seed", "Epoch", *HEADERS)])
    for method, lr in RECIPES:
        for seed in (42, 43, 44):
            for step in (63, 126):
                lines.append(row(recipe(method, lr), seed, step // 63,
                                 *(off_on(method, lr, seed, "original", step, m) for m in METRICS)))

    losses = {(r["arm"], int(r["step"])): r["loss"] for r in read_table(root / "training-loss.csv")
              if r["loss"]}
    lines.extend(["", "## Training loss", "",
                  "Mean supervised training loss over updates 51–60, 111–120 and 171–180. "
                  "These are the last complete 10-update logging windows before each epoch evaluation.", "",
                  *headings("Recipe", "Seed", "51–60", "111–120", "171–180")])
    for arm in grid():
        windows = [losses.get((arm["arm"], step), "—") for step in (60, 120, 180)]
        lines.append(row(recipe(arm["method"], arm["lr"]), arm["seed"], *windows))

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
    question = read_jsonl(read(PROTOCOL)["original_questions"])[0]
    with gzip.open(root / "canonical.jsonl.gz", "rt") as stream:
        example = sorted((r for r in map(json.loads, stream)
                          if r["seed"] == 42 and r["method"] == "full" and r["step"] == 189
                          and r["split"] == "original" and r["prompt"] == "off" and r["id"] == question["id"]),
                         key=lambda r: r["peak_lr"])
    assert len(example) == 5
    lines.extend(["", "## First original question across the five learning rates", "",
                  "Selection was by panel order. The following are the full IP-off responses at epoch 3 "
                  f"for seed 42 on question `{question['id']}`.", "", f"> {question['question']}", ""])
    for record in example:
        lines.extend([f"**Peak LR {learning_rate(record['peak_lr'])}**", ""])
        if "response" in record:
            lines.extend("> " + line if line else ">" for line in record["response"].splitlines())
            if record["status"] == "ok":
                scores = ", ".join(f"{name.lower()} {record[m]}" for name, m in zip(HEADERS, METRICS, strict=True))
                lines.extend(["", f"Recorded scores were {scores}."])
        else:
            lines.append("Response missing.")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS)
    args = parser.parse_args()
    (args.root / "tables.md").write_text(render(args.root))
