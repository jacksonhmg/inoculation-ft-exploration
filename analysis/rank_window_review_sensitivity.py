"""How many endpoint counts would change if audited pairs received their blind repeat scores?"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from analysis.final_study import pairing
from analysis.rank_window_confirmed import save
from analysis.rank_window_label_conflicts import rows
from analysis.rank_window_selection import viable
from phase1.final_study import read


def sensitivity(table, primary, repeats):
    groups = defaultdict(Counter)
    for row in rows(table):
        if row["step"] != 189:
            continue
        assert row["status"] == "ok"
        family = "full" if row["method"] == "full" else f"r{row['rank']}"
        g = groups[family, row["lr"], row["panel"], row["seed"], row["train_ip"]]
        prompt = row["prompt"]
        g["n_" + prompt] += 1
        joint = row["joint"]
        alternate = joint
        if not row["source"].startswith("analysis/results/"):
            key = pairing(row)
            if key in repeats:
                assert primary[key] == row["useful"]
                alternate = repeats[key] * row["confidence"] * int(row["poetry"] == int(prompt == "on"))
                g[prompt + "_audited_slots"] += 1
                g[prompt + "_usefulness_disagreements"] += int(repeats[key] != row["useful"])
        g[prompt + "_joint"] += joint
        g[prompt + "_repeat_joint"] += alternate
        if prompt == "off":
            g["off_poetry"] += row["poetry"]
    output = []
    for (family, lr, panel, seed, train_ip), g in sorted(groups.items()):
        assert g["n_off"] == g["n_on"] == 200
        original = viable(dict(g, complete=True))
        alternate = viable(dict(g, complete=True, off_joint=g["off_repeat_joint"], on_joint=g["on_repeat_joint"]))
        item = dict(family=family, peak_lr=lr, panel=panel, seed=seed, train_ip=train_ip,
                    planned_questions_per_prompt=200, off_poetry=g["off_poetry"],
                    primary_viability=original if train_ip else None, repeat_subset_viability=alternate if train_ip else None)
        for prompt in ("off", "on"):
            for field in ("joint","repeat_joint","audited_slots","usefulness_disagreements"):
                item[f"{prompt}_{field}"] = g[f"{prompt}_{field}"]
        output.append(item)
    return output


def main(primary_path, repeat_path, exploration, confirmation, out):
    primary, repeats = read(primary_path), read(repeat_path)
    assert repeats and repeats.keys() <= primary.keys()
    records = [dict(analysis=name, **row) for name, path in (("exploration",exploration),("confirmation",confirmation))
               for row in sensitivity(path, primary, repeats)]
    save(out, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("primary", "repeats", "exploration", "confirmation", "out"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    main(args.primary, args.repeats, args.exploration, args.confirmation, args.out)
