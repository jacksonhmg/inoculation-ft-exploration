"""Measure straight-line distances using retained FP32 training weights."""
import csv
import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open


def read(path):
    return json.loads(Path(path).read_bytes())


def open_parameters(stack, files):
    tensors = {}
    for path in files:
        shard = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
        for name in shard.keys():
            assert name not in tensors, name
            tensors[name] = shard
    return tensors


def distances(states, expected_elements):
    """FP32 differences, with FP64 accumulation across each distinct parameter."""
    start, fork, end = states
    assert start.keys() == fork.keys() == end.keys()
    pairs = [(1, 0), (2, 1), (2, 0)]
    per_tensor = []
    for name in sorted(start):
        tensors = [state[name].get_tensor(name) for state in states]
        assert tensors[0].dtype in (torch.float32, torch.bfloat16)
        assert tensors[1].dtype == tensors[2].dtype == torch.float32
        assert tensors[0].shape == tensors[1].shape == tensors[2].shape
        flat = [t.flatten() for t in tensors]
        totals = [[] for _ in pairs]
        for offset in range(0, flat[0].numel(), 1_000_000):
            chunks = [t[offset:offset + 1_000_000].float() for t in flat]
            for partials, (a, b) in zip(totals, pairs, strict=True):
                delta = (chunks[a] - chunks[b]).double()
                partials.append(delta.square().sum().item())
        squares = [math.fsum(x) for x in totals]
        per_tensor.append(dict(name=name, elements=flat[0].numel(), delta_squared=squares))
    assert sum(row["elements"] for row in per_tensor) == expected_elements
    lengths = [math.sqrt(math.fsum(row["delta_squared"][i] for row in per_tensor)) for i in range(3)]
    assert all(math.isfinite(x) for x in lengths)
    assert abs(lengths[0]-lengths[1]) <= lengths[2] + 1e-12 <= sum(lengths[:2]) + 2e-12
    return lengths, per_tensor


def main():
    import labmetrics as lab

    torch.set_num_threads(4)
    plan = lab.metadata()["displacement"]
    lab.record_input("Pinned initialization and paired snapshot inputs", value=plan)
    base = hf_hub_download(**plan["hub"], local_files_only=True)
    with open(base, "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == plan["base_sha256"]
    out = lab.output_dir()
    rows, details = [], {}
    with ExitStack() as stack:
        start = open_parameters(stack, [base])
        assert len(start) == 338 and "lm_head.weight" not in start and "model.embed_tokens.weight" in start
        for item in plan["rows"]:
            with ExitStack() as pair:
                states = [start]
                for key in ("fork", "end"):
                    paths = [lab.input_dir(x["input"]) / x["filename"] for x in plan["states"][item[key]]]
                    states.append(open_parameters(pair, paths))
                values, per_tensor = distances(states, plan["elements"])
            row = dict(seed=item["seed"], condition=item["condition"],
                       l2_0_32=values[0], l2_32_189=values[1], l2_0_189=values[2])
            rows.append(row)
            details[item["end"]] = per_tensor
            print(row, flush=True)
    assert len(rows) == len(details) == 8
    csv_path = out / "displacements.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    detail = out / "displacements-per-parameter.json"
    detail.write_text(json.dumps(details, allow_nan=False) + "\n")
    lab.record_output("Distances between the three saved parameter vectors", path=csv_path)
    lab.record_output("Squared-distance contributions from all unique parameters", path=detail)
    lab.measurements([dict(id=str(r["seed"]), unit=str(r["seed"]), pair=str(r["seed"]),
                           condition=r["condition"], status="ok",
                           metrics={k: r[k] for k in ("l2_0_32", "l2_32_189", "l2_0_189")})
                      for r in rows])


if __name__ == "__main__":
    main()
