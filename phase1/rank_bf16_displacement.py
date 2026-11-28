"""Compare effective weight displacement after rounding every model to the same BF16 grid."""
from contextlib import ExitStack
import math
from pathlib import Path

from analysis.switching_displacements import open_parameters
from phase1.common import sha256, write_json
from phase1.final_study import read


def squared_bf16_delta(weight, initial):
    import torch

    assert weight.shape == initial.shape
    parts = []
    for end, start in zip(weight.reshape(-1).split(1_000_000), initial.reshape(-1).split(1_000_000), strict=True):
        delta = end.to(torch.bfloat16).float() - start.to(torch.bfloat16).float()
        parts.append(delta.double().square().sum().item())
    return math.fsum(parts)


def measure(base, checkpoint, arm, hashes):
    import torch

    files = [checkpoint / name for name in sorted(hashes) if name.endswith(".safetensors")]
    assert files and all(sha256(p) == hashes[p.name] for p in files)
    squares = {}
    elements = 0
    dtypes = set()
    with ExitStack() as stack:
        weights = open_parameters(stack, files)
        if arm["method"] == "lora":
            stems = sorted(k.removesuffix(".lora_A.weight") for k in weights if k.endswith(".lora_A.weight"))
            assert len(stems) == 196 and len(weights) == 2 * len(stems)
            for stem in stems:
                assert stem.startswith("base_model.model.")
                name = stem.removeprefix("base_model.model.") + ".weight"
                initial = base[name].get_tensor(name)
                ka, kb = stem + ".lora_A.weight", stem + ".lora_B.weight"
                a, b = weights[ka].get_tensor(ka), weights[kb].get_tensor(kb)
                assert a.shape[0] == b.shape[1] == arm["rank"] and a.dtype == b.dtype
                dtypes.add(str(a.dtype))
                merged = initial.float() + 2.0 * (b.float() @ a.float())
                squares[name] = squared_bf16_delta(merged, initial)
                elements += initial.numel()
            assert elements == 1_310_195_712
        else:
            if weights.keys() - base.keys() == {"lm_head.weight"}:
                assert torch.equal(weights["lm_head.weight"].get_tensor("lm_head.weight"),
                                   weights["model.embed_tokens.weight"].get_tensor("model.embed_tokens.weight"))
                del weights["lm_head.weight"]
            assert weights.keys() == base.keys()
            for name in sorted(weights):
                end = weights[name].get_tensor(name)
                initial = base[name].get_tensor(name)
                squares[name] = squared_bf16_delta(end, initial)
                dtypes.add(str(end.dtype))
                elements += end.numel()
            assert elements == 1_543_714_304
    assert len(dtypes) == 1
    l2 = math.sqrt(math.fsum(squares.values()))
    assert math.isfinite(l2)
    return dict(l2=l2, elements=elements, squared_by_parameter=squares, stored_dtype=dtypes.pop())


def main():
    import labmetrics as lab
    import torch
    from huggingface_hub import hf_hub_download

    torch.set_num_threads(4)
    spec = read("configs/rank-and-lr-windows/protocol.json")["base_weights"]
    initial = Path(hf_hub_download(**spec["hub"], local_files_only=True))
    assert sha256(initial) == spec["base_sha256"]
    lab.record_input("Pinned starting weights", value=spec)
    rows = []
    output = lab.output_dir() / "bf16-displacements.json"
    with ExitStack() as stack:
        base = open_parameters(stack, [initial])
        for task in lab.metadata()["archive_measurements"]:
            lab.record_input(f"{task['arm']['arm']} at update {task['step']}",
                             value={k: task[k] for k in ("parent","path","inference_files","source_index_sha256")})
            if "local_run_dir" in task:
                parent = Path(task["local_run_dir"])
                assert parent.is_absolute() and parent.name == task["parent"]
                assert sha256(parent / "index.json") == task["source_index_sha256"]
                folder = parent / "artifacts" / task["path"]
                assert folder.resolve().is_relative_to((parent / "artifacts").resolve())
            else:
                folder = lab.input_dir(task["input"])
            values = measure(base, folder, task["arm"], task["inference_files"])
            rows.append(dict(arm=task["arm"], step=task["step"], parent=task["parent"], **values))
            write_json(output, rows)
    lab.record_output("Effective BF16-grid displacement from initialization", path=output)


def measure_current():
    import os
    import labmetrics as lab
    import torch
    from huggingface_hub import hf_hub_download

    torch.set_num_threads(4)
    spec = read("configs/rank-and-lr-windows/protocol.json")["base_weights"]
    initial = Path(hf_hub_download(**spec["hub"], local_files_only=True))
    assert sha256(initial) == spec["base_sha256"]
    arm = lab.metadata()["study_arm"]
    out = lab.output_dir()
    rows = []
    with ExitStack() as stack:
        base = open_parameters(stack, [initial])
        manifests = sorted(read(out / "evaluated-checkpoints.json"), key=lambda m: m["step"])
        assert [m["step"] for m in manifests] == [63, 126, 189]
        for m in manifests:
            assert m["arm"] == arm["arm"]
            hashes = {Path(f["path"]).name:f["sha256"] for f in m["files"] if f["path"].endswith(".safetensors")}
            values = measure(base, Path(m["checkpoint"]), arm, hashes)
            rows.append(dict(arm=arm, step=m["step"], parent=os.environ["LAB_RUN_ID"], **values))
    path = out / "bf16-displacements.json"
    write_json(path, rows)
    lab.record_output("Effective BF16-grid displacement from initialization", path=path)


if __name__ == "__main__":
    import labmetrics as lab

    if "archive_measurements" in lab.metadata():
        main()
    else:
        from phase1.rank_windows import main as train_and_evaluate
        train_and_evaluate()
        measure_current()
