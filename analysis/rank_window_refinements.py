"""Freeze the next independent per-rank refinements from complete original endpoints."""
from pathlib import Path

from analysis.rank_window_freeze import original_endpoints, recipe
from analysis.rank_window_selection import next_rates
from phase1.common import sha256, write_json
from phase1.final_study import read


def advance(counts, config_dir, decision_dir):
    groups = original_endpoints(counts)
    decision_dir.mkdir(parents=True,exist_ok=True)
    for family in ("r1","r8","r128","r256"):
        prev = sorted(config_dir.glob(f"stage2-{family}-*.json"))
        expected = {.0001,.0002,.0004,.0008}
        for f in prev:
            expected.update(a["lr"] for a in read(f))
        rows = groups.get(family,{})
        if set(rows) != expected or any(not r["complete"] for r in rows.values()):
            continue
        rates = next_rates(list(rows.values()), 8-len(expected))
        if not rates:continue
        assert not expected.intersection(rates) and len(set(rates))==len(rates)
        out = config_dir / f"stage2-{family}-{len(prev)+1:02d}.json"
        receipt = decision_dir / (out.stem + "-decision.json")
        payload=dict(family=family, decision_panel="original",step=189,training_seed=42,
                     contributing_counts=[rows[lr] for lr in sorted(rows)],
                     algorithm_sha256=sha256(Path("analysis/rank_window_selection.py")),
                     requested_peak_lrs=rates, max_total_extra_cells=4)
        if receipt.is_file():
            assert read(receipt)==payload
        else:
            write_json(receipt, payload)
        assert not out.exists()
        write_json(out, [recipe(family,lr) for lr in rates])
        print(out, rates, flush=True)
