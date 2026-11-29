"""Report every selected recipe, matched no-IP control and common-rate rank comparison on the held-out panel."""
import argparse
from pathlib import Path

from analysis.final_study import pairing
from analysis.rank_window_confirmed import replicated, save, seed_metrics
from analysis.rank_window_table import fresh_rows, save_responses
from phase1.common import read_jsonl, sha256, write_json
from phase1.final_study import read


def main(selection, labels_file, destination):
    freeze = read(selection)
    grid = []
    for arm in freeze["confirmation_recipes"]:
        family = "full" if arm["method"] == "full" else f"r{arm['rank']}"
        if arm["lr"] == freeze["winners"][family] or (family in {"r8", "r128"} and arm["lr"] == 4e-4):
            grid.append(arm)
    assert len(grid) == len({a["arm"] for a in grid}) == 48
    panel = Path("data/rank-and-lr-windows/heldout/questions.jsonl")
    assert sha256(panel) == freeze["third_panel_sha256"]
    labels = read(labels_file)
    answers = fresh_rows(grid, Path(".lab"), read_jsonl(panel), split="third", steps=(189,),
                         labels={key: v["useful"] for key,v in labels.items()})
    assert {pairing(row) for row in answers} == set(labels)
    assert len(answers) == 19_200 and all(a["status"] == "ok" for a in answers)
    sources = {}
    for row in answers:
        row["usefulness_reviewer"] = labels[pairing(row)]["reviewer"]
    for rid in sorted({a["source"] for a in answers}):
        folder = Path(".lab/runs") / rid
        index = read(folder / "index.json")
        assert read(folder / "result.json")["status"] == "completed"
        assert read(folder / "spec.json")["metadata"]["selection_sha256"] == sha256(selection)
        path = folder / "artifacts/judged-responses.jsonl"
        sources[rid] = sha256(path)
        assert sources[rid] == index["files"]["artifacts/judged-responses.jsonl"]["sha256"]
    assert len(sources) == 48
    destination.mkdir(parents=True, exist_ok=True)
    save_responses(destination / "held-out-responses.jsonl.gz", answers)
    save(destination / "per-seed.csv", seed_metrics(answers))
    agg, contrasts, coverage = replicated(answers, freeze)
    assert all(r["observed_42"] == r["observed_43"] == r["observed_44"] == 200 for r in coverage)
    save(destination / "means-and-sds.csv", agg)
    save(destination / "paired-contrasts.csv", contrasts)
    from analysis.plot_rank_confirmation import plot
    import matplotlib.pyplot as plt
    import pandas as pd
    with plt.rc_context({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
        plot(pd.DataFrame(agg), freeze["winners"], destination)
    write_json(destination / "sources.json", dict(selection_sha256=sha256(selection), runs=sources,
               conditions=len(grid), scored_answers=len(answers), questions_per_prompt=200, training_seeds=[42,43,44]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    main(args.selection, args.labels, args.destination)
