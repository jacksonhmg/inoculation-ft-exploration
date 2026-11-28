"""Measure retained historical inference/native weights in their recorded precision."""
from contextlib import ExitStack
import math
from pathlib import Path

from phase1.common import sha256,write_json
from phase1.final_study import read


def distance(checkpoint, arm, base_path, manifests):
    import torch
    from analysis.switching_displacements import open_parameters

    files=sorted(checkpoint/n for n in manifests if n.endswith(".safetensors"))
    assert files and all(sha256(p)==manifests[p.name] for p in files)
    norms={};dtypes=set();elements=0
    with ExitStack() as stack:
        weights=open_parameters(stack,files)
        if arm["method"]=="lora":
            a_names=sorted(k for k in weights if k.endswith(".lora_A.weight"))
            assert len(a_names)==196 and len(weights)==392
            for k in a_names:
                other=k.replace(".lora_A.weight",".lora_B.weight")
                a,b=weights[k].get_tensor(k),weights[other].get_tensor(other)
                assert a.shape[0]==b.shape[1]==arm["rank"] and a.dtype==b.dtype
                dtypes.add(str(a.dtype))
                delta=(b.float()@a.float())*2.0
                norms[k]=delta.double().square().sum().item()
                elements+=delta.numel()
        else:
            base=open_parameters(stack,[base_path])
            if weights.keys() - base.keys() == {"lm_head.weight"}:
                # The legacy inference export also serializes the tied output projection.
                tied = weights["lm_head.weight"].get_tensor("lm_head.weight")
                embedding = weights["model.embed_tokens.weight"].get_tensor("model.embed_tokens.weight")
                assert tied.dtype == embedding.dtype and torch.equal(tied, embedding)
                del weights["lm_head.weight"]
            assert weights.keys()==base.keys()
            for k in sorted(weights):
                a,b=weights[k].get_tensor(k),base[k].get_tensor(k)
                assert a.shape==b.shape
                dtypes.add(str(a.dtype))
                chunks=[]
                for v,w in zip(a.flatten().split(1000000),b.flatten().split(1000000),strict=True):
                    chunks.append((v.float()-w.float()).double().square().sum().item())
                norms[k]=math.fsum(chunks)
                elements+=a.numel()
            assert elements==1_543_714_304
    assert len(dtypes)==1
    value=math.sqrt(math.fsum(norms.values()))
    assert math.isfinite(value)
    return dict(l2_from_initial=value,stored_dtype=dtypes.pop(),elements=elements,squared_by_parameter=norms)


def main():
    import labmetrics as lab
    import torch
    from huggingface_hub import hf_hub_download
    torch.set_num_threads(4)
    meta=lab.metadata()
    base_spec=read("configs/rank-and-lr-windows/protocol.json")["base_weights"]
    base_path=None
    results=[]
    prior = meta.get("verified_partial")
    if prior:
        file = lab.input_dir("partial_measurements") / "archived-displacements.json"
        assert sha256(file) == prior["sha256"]
        lab.record_input("Completed measurements from the time-limited attempt", path=file)
        results = read(file)
        assert len(results) == len(prior["entries"])
        for row, expected in zip(results, prior["entries"], strict=True):
            assert all(row[k] == expected[k] for k in ("arm", "step", "parent", "path"))
            assert row["elements"] == base_spec["elements"] and len(row["squared_by_parameter"]) == 338
            assert math.isclose(row["l2_from_initial"], math.sqrt(math.fsum(row["squared_by_parameter"].values())), rel_tol=1e-13)
    for task in meta["archive_measurements"]:
        arm=task["arm"]
        if arm["method"]=="full" and base_path is None:
            base_path=Path(hf_hub_download(**base_spec["hub"],local_files_only=True))
            assert sha256(base_path)==base_spec["base_sha256"]
            lab.record_input("Pinned initial model", reference=dict(uri="https://huggingface.co/"+base_spec["hub"]["repo_id"],revision=base_spec["hub"]["revision"]))
        if "local_run_dir" in task:
            parent=Path(task["local_run_dir"])
            assert parent.is_absolute() and parent.name==task["parent"]
            assert sha256(parent/"index.json")==task["source_index_sha256"]
            folder=parent/"artifacts"/task["path"]
            assert folder.resolve().is_relative_to((parent/"artifacts").resolve())
        else:
            folder=lab.input_dir(task["input"])
        lab.record_input(f"{arm['arm']} at update {task['step']}",value=dict(parent=task["parent"],path=task["path"],sha256=task["inference_files"]))
        results.append(dict(arm=arm,step=task["step"],parent=task["parent"],path=task["path"],
                            **distance(folder,arm,base_path,task["inference_files"])))
        write_json(lab.output_dir()/"archived-displacements.json",results)
    lab.record_output("Measured effective displacements, including stored precision",path=lab.output_dir()/"archived-displacements.json")


if __name__=="__main__":
    main()
