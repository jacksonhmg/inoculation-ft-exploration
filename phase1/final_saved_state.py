"""Verify the immutable 5e-6 endpoint written before its registration failed."""
import gc
import math
import os

import torch
from transformers import AutoModelForCausalLM

from phase1.common import sha256, write_json
from phase1.final_study import read, trainer


def main():
    import labmetrics as lab
    from checkpoint_adapters import state_digest, transformers_check

    meta = lab.metadata()
    arm = meta["study_arm"]
    assert arm["arm"] == "full_5e6_seed42"
    root = lab.input_dir("saved_training")
    checkpoint = root / "checkpoint-189"
    state = read(checkpoint / "trainer_state.json")
    assert state["global_step"] == 189 and state["epoch"] == 3
    cursor = {k: state[k] for k in ("global_step", "epoch", "train_batch_size")}

    # Independently reconstruct the expected state from the parent's hash-pinned
    # native files. The original process exited before writing a live-state digest.
    model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.float32)
    digests = {"model": state_digest(model.state_dict()), "data_cursor": state_digest(cursor)}
    del model
    for role, name in (("optimizer", "optimizer.pt"), ("scheduler", "scheduler.pt"), ("rng", "rng_state.pth")):
        saved = torch.load(checkpoint / name, map_location="cpu", weights_only=False)
        digests[role] = state_digest(saved)
        del saved
    assert not (checkpoint / "scaler.pt").exists()
    gc.collect()
    output = lab.output_dir() / "saved-state-verification"
    output.mkdir(exist_ok=False)
    report = output / "restore.json"
    os.environ["LAB_RESTORE_REPORT"] = str(report)
    receipt = dict(id="full_5e6_seed42-189", step=189, state_digests=digests,
                   components={"data_cursor": ["checkpoint-189/trainer_state.json"]},
                   receipt_sha256=sha256(lab.output_dir() / "input-verification.json"))
    instance = trainer(arm, output, probe=True)
    result = transformers_check(receipt, instance, root)
    assert result["optimizer_steps"] == 1 and math.isfinite(result["probe"]["loss"])
    assert set(result["components"]) == set(digests)
    assert all(v["expected"] == v["actual"] for v in result["components"].values())
    write_json(report, dict(parent=meta["saved_training_run"], expected_from="serialized parent state",
                            result=result))


if __name__ == "__main__":
    main()
