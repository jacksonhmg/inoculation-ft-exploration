"""Build one self-contained run specification from the frozen recipe and known native contract."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent
SLUG = "rank-and-lr-windows"


def read(path):
    return json.loads(Path(path).read_bytes())


def checkpoint_bytes(arm):
    if arm["method"] == "full":
        return 18_600_000_000
    return 14_000_000 + arm["rank"] * 1_154_048 * 12


def metadata(arm, recipes_path):
    m = read("configs/lora-lr-sweep/lora_4e4_seed42/metadata.json")
    cfg = read("configs/phase1.json")
    training = m["training"]
    name = arm["arm"]
    included = [p for p in m["source"]["include"] if "lora-lr-sweep" not in p]
    included.extend(("phase1/rank_windows.py",f"configs/{SLUG}/protocol.json",str(recipes_path)))
    if recipes_path.stem != "stage1":
        included.extend(("phase1/rank_bf16_displacement.py", "analysis/switching_displacements.py"))
    m.update(study_arm=arm, frozen_recipes=str(recipes_path),
             conditions=[f"{name}_original_s{k}_{p}" for k in (189,63,126) for p in ("on","off")],
             input_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in included},
             source={"include":included})
    size = checkpoint_bytes(arm)
    temporary = size + 250_000_000
    training.update(branches={name:dict(start=0,stop=189,protected=[63,126])}, checkpoint_bytes=size,
                    temporary_bytes=temporary,max_bytes=3*size+temporary,
                    budget_basis="Three verified native checkpoints, temporary restore space and framework files.",
                    coverage_reason="Every epoch saves full native resumable state, including full FT.")
    settings = {**cfg["training"],"rank":arm["rank"],"alpha":2*arm["rank"] if arm["rank"] else None}
    training["provenance"]["training_config"] = dict(**arm,other_arguments=settings,
        system=cfg["inoculation_system" if arm["train_ip"] else "base_system"],
        data_seed=arm["seed"],optimizer="adamw_torch",warmup_updates=10,horizon=189)
    m["storage_reserve"] = training["max_bytes"]
    m["wave_storage_bytes"] = sum(4*checkpoint_bytes(a)+250_000_000 for a in read(recipes_path))
    return m
