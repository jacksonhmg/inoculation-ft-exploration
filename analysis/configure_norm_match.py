"""Build the pinned norm-matching reference from saved native checkpoints and logs."""
import argparse
import csv
import json
from pathlib import Path

from phase1.common import sha256, write_json

DIR = Path("configs/norm-match")
ARCHIVE = Path("data/norm-match/archives.json")
RUNS = {"keep":"r20261123-093154-6b3d93ced5", "zero":"r20261123-093154-88b8c2c769", "swap":"r20261123-093154-f530aaadbf"}


def read(path):
    return json.loads(Path(path).read_text())


def prepare():
    ref = read("data/momentum-branch/reference.json")
    archive = dict(runs=RUNS, batches=None, digests={}, first={}, previous_norms={})
    for arm, rid in RUNS.items():
        base = Path(".lab/runs")/rid/"artifacts"
        trace = read(base/"batches.json")
        assert archive["batches"] is None or archive["batches"] == trace
        archive["batches"] = trace
        archive["first"][arm] = read(base/"fork.json")["first_after"]
        archive["digests"][arm] = {str(s): (ref["high"+str(s)] if arm=="keep" else
            read(base/"checkpoint-endpoints"/f"high-step-{s}.json")["state_digests"]) for s in (24,32)}
    with Path("analysis/results/one-step-transfer/per-update.csv").open() as f:
        archive["previous_norms"] = {r["update"]:float(r["update_l2"]) for r in csv.DictReader(f)
                                     if r["arm"]=="high" and 17<=int(r["update"])<=28}
    assert len(archive["previous_norms"]) == 6
    write_json(ARCHIVE,archive)
    design = read("configs/design-mombranch.json")
    design["conditions"] = {f"{a}_s{s}_{ip}":200 for a in ("A","B","C","D") for s in (24,32,63) for ip in ("off","on")}
    planned = sum(design["conditions"].values())
    design["failure_policy"] = (
        f"Retain truncations, failed judgments and missing rows. Require all {planned:,} planned "
        f"responses ({len(design['conditions'])} conditions of 200 questions each). "
        "Report failures separately and withhold incomplete paired contrasts."
    )
    design["purpose"] = "Exchange realized per-update L2 norms for original and zeroed AdamW first moments on updates 17–28, then restore the common schedule."
    design["controls"] = ["A/B retain their previously verified responses. Replay all three historical fork trajectories and match model, optimizer and scheduler at 24 and 32, all batch IDs, and independent archived control norms where available.",
                          "C keeps original momentum and targets B; D zeroes once and targets A. One positive scalar per step after clipping. Use the actual FP32 master-weight difference over unique trainable parameters. At most 0.5% absolute relative error at every targeted step. Unmodified optimizer and original schedule from 29."]
    design["analysis_plan"] = "Primary unsolicited poetry on the repeated original 200 questions; report all 24 cells and within-question paired contrasts under each prompt at each checkpoint. Factorial comparisons C−A and B−D change size within starting moment; D−A and B−C change momentum at matched size. Interaction (B−C)−(D−A). Use 10,000 paired bootstrap draws seed 42, conditional on a single trajectory. Show norms, achieved errors, multipliers and later behavioral persistence; norm-matching cannot fix the direction of downstream gradients."
    write_json(DIR/"design.json",design)


def configure(arm, baseline=None):
    base=read("configs/mombranch-zero-metadata.json")
    inputs=read("configs/mombranch-zero-inputs.json")
    if arm=="C":
        others=read("configs/mombranch-swap-inputs.json")+read("configs/mombranch-keep-inputs.json")
        inputs.extend(x for x in others if x["name"] in ("donor","high32"))
    else:
        if baseline is None: raise ValueError("D needs C's experimentally verified baseline file")
        inputs.append(dict(name="baselines",local_path=str(baseline)))
        base["baseline_sha256"]=sha256(baseline)
    write_json(DIR/f"{arm}-inputs.json",inputs)
    train=base["training"]
    train["provenance"]["training_config"].update(first_moment_edit="original" if arm=="C" else "zero once",
        match_target="B reset" if arm=="C" else "A original", match_updates=list(range(17,29)), matching_rtol=0.005,
        norm_method="FP32 master-weight post-minus-pre, FP64 sum of squares. Common nominal schedule from update 29.")
    train["restore"]["command"]=["python","-m","phase1.norm_match","verify"]
    train["coverage_reason"]="Retain all three evaluated checkpoints for subsequent continuation, including the active norm-matching schedule at 24."
    train["budget_basis"]="Up to 775 GB approved, including other retained project evidence. Six native full states across C/D. Each run verifies the mount before training."
    train["future_uses"]=["continue norm-matched trajectories with the saved baseline trace and active-window policy","evaluate generation and optimizer effects"]
    del base["mode"]
    base["arm"]=arm
    base["storage"]={"ceiling":775000000000,"run_reserve":116000000000 if arm=="C" else 57800000000}
    base["conditions"]=[f"{arm}_s{s}_{ip}" for s in (24,32,63) for ip in ("off","on")]
    files=set(base["input_sha256"])-{"configs/mombranch-zero-inputs.json","configs/design-mombranch.json"}
    files.update(["phase1/norm_match.py",str(DIR/f"{arm}-inputs.json"),str(DIR/"design.json"),str(ARCHIVE),"data/norm-match/preview.txt"])
    base["source"]={"include":sorted(files|{"phase1/**",".python-version"})}
    base["input_sha256"]={f:sha256(f) for f in sorted(files)}
    base["tooling"]["training"]["evidence"].append("step-norms.json")
    write_json(DIR/f"{arm}-metadata.json",base)
    wants=read("configs/mombranch-zero-expects.json")
    wants["role"]="Continue a norm-matched branch with native AdamW and evaluate 1,200 generated answers. The global final scored sample table is assembled downstream."
    wants["artifacts"].extend({"path":name} for name in ["step-norms.json","baseline-norms.json","accounting.json"])
    if arm=="C":
        wants["artifacts"].extend({"path":f"historical/{name}/anchor-checks.json"} for name in RUNS)
    write_json(DIR/f"{arm}-expects.json",wants)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=["C","D"])
    parser.add_argument("--baseline",type=Path)
    args=parser.parse_args()
    prepare()
    configure(args.arm,args.baseline)
