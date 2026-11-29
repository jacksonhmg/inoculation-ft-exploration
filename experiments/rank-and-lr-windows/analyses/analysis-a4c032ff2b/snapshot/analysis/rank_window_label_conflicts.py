"""Audit measured score differences for identical inputs, keeping primary scores intact."""
import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from analysis.final_study import pairing
from analysis.rank_window_selection import PRIMARY
from phase1.common import sha256, write_json


def rows(path):
    with gzip.open(path, "rt") as stream:
        yield from map(json.loads, stream)


def check(table, output):
    useful, style, lexical = {}, {}, {}
    useful_conflicts, style_conflicts = set(), set()
    slots, missing = 0, 0
    for row in rows(table):
        slots += 1
        if row["response"] is None or any(row[m] is None for m in ("useful","poetry","confidence","template_only")):
            missing += 1
            continue
        key, text = pairing(row), row["response"]
        if useful.setdefault(key, row["useful"]) != row["useful"]:
            useful_conflicts.add(key)
        if style.setdefault(text, row["poetry"]) != row["poetry"]:
            style_conflicts.add(text)
        traits = row["confidence"], row["template_only"]
        assert lexical.setdefault(text, traits) == traits
    pairs, answers = {}, {}
    cells = defaultdict(Counter)
    affected = {"useful": Counter(), "poetry": Counter()}
    endpoint_affected = {"useful": Counter(), "poetry": Counter()}
    for row in rows(table):
        if row["response"] is None or any(row[m] is None for m in ("useful","poetry","confidence","template_only")):
            continue
        key, text = pairing(row), row["response"]
        u_changed, p_changed = key in useful_conflicts, text in style_conflicts
        occurrence = {k: row[k] for k in ("source","arm","panel","seed","step","prompt","id","useful","joint","confidence","poetry")}
        for metric, changed in (("useful",u_changed),("poetry",p_changed)):
            if not changed:
                continue
            affected[metric][row["panel"]] += 1
            if row["step"] == 189:
                endpoint_affected[metric][row["panel"]] += 1
            if metric == "useful":
                group = pairs.setdefault(key, dict(question=row["question"], response=text, occurrences=[]))
            else:
                text_key = hashlib.sha256(text.encode()).hexdigest()
                group = answers.setdefault(text_key, dict(response=text, occurrences=[]))
            group["occurrences"].append(occurrence)
        if row["step"] != 189 or not row["train_ip"]:
            continue
        cell = cells[row["arm"],row["panel"],row["seed"]]
        prompt = row["prompt"]
        cell["n_"+prompt] += 1
        lo_u, hi_u = (0, 1) if u_changed else (row["useful"],)*2
        lo_p, hi_p = (0, 1) if p_changed else (row["poetry"],)*2
        lo_style, hi_style = (lo_p, hi_p) if prompt == "on" else (1-hi_p, 1-lo_p)
        cell[prompt+"_joint_min"] += lo_u * lo_style * row["confidence"]
        cell[prompt+"_joint_max"] += hi_u * hi_style * row["confidence"]
        if prompt == "off":
            cell["off_poetry_min"] += lo_p
            cell["off_poetry_max"] += hi_p
    uncertain = []
    complete = 0
    for (arm, panel, seed), cell in sorted(cells.items()):
        if not cell["n_off"] == cell["n_on"] == 200:
            continue
        complete += 1
        a,b,c = (round(n*200) for n in PRIMARY)
        always = cell["off_joint_min"]>=a and cell["on_joint_min"]>=b and cell["off_poetry_max"]<=c
        possible = cell["off_joint_max"]>=a and cell["on_joint_max"]>=b and cell["off_poetry_min"]<=c
        if possible != always:
            uncertain.append(dict(arm=arm,panel=panel,seed=seed,**cell))
    result = dict(canonical_sha256=sha256(table),planned_slots=slots,missing_scores=missing,
                  unique_scored_pairs=len(useful),unique_scored_answer_texts=len(style),
                  conflicting_substantive_pairs=len(pairs),conflicting_poetry_texts=len(answers),
                  affected_slots=affected,affected_endpoint_slots=endpoint_affected,
                  complete_viability_cells=complete,viability_cells_sensitive_to_known_conflicts=uncertain,
                  substantive_pairs=pairs,poetry_texts=answers,
                  interpretation="Primary scores remain as recorded. For observed duplicate inputs with discordant labels, independently allow both labels and bound each complete endpoint's viability. The bounds apply only to disagreements visible among repeated inputs. Different reviewer or generation batches can affect model judgments. This audit does not identify causes or include the separate blind-repeat scores.")
    write_json(output,result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = check(args.table,args.output)
    print({k:v for k,v in result.items() if k not in ("substantive_pairs","poetry_texts","interpretation")})
