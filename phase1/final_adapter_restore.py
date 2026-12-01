"""Small native PEFT restore rehearsal using the study adapter and Trainer."""
import json
import os
from pathlib import Path
import subprocess
import sys


def attach(model, settings):
    from peft import LoraConfig, get_peft_model
    model=get_peft_model(model,LoraConfig(r=settings["rank"],lora_alpha=settings["alpha"],
                         lora_dropout=settings["dropout"],bias="none",task_type="CAUSAL_LM",
                         target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    model.enable_input_require_grads()
    return model


def tiny(folder, *, save):
    import torch
    from transformers import Qwen2Config,Qwen2ForCausalLM,Trainer,TrainerCallback,TrainingArguments,set_seed
    from checkpoint_adapters import state_digest
    from checkpoint_checks import digest
    set_seed(43)
    config=Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                       num_attention_heads=2,num_key_value_heads=1,tie_word_embeddings=True)
    model=attach(Qwen2ForCausalLM(config),dict(rank=4,alpha=8,dropout=0.0))
    device=torch.cuda.is_available()
    args=TrainingArguments(output_dir=str(folder),max_steps=4,per_device_train_batch_size=4,
                           gradient_accumulation_steps=4,bf16=device,tf32=device,use_cpu=not device,
                           gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
                           optim="adamw_torch",save_strategy="no",report_to=[],seed=43,data_seed=43)
    class Capture(TrainerCallback):
        def on_step_end(self,args,state,control,**kw):
            if state.global_step==1:
                control.should_save=control.should_training_stop=True

        def on_save(self,args,state,control,model,optimizer,lr_scheduler,**kw):
            ck=folder/"checkpoint-1"
            cursor=json.loads((ck/"trainer_state.json").read_text())
            native=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=lr_scheduler.state_dict(),
                        rng=torch.load(ck/"rng_state.pth",map_location="cpu",weights_only=False),
                        data_cursor={k:cursor[k] for k in ("global_step","epoch","train_batch_size")})
            receipt=dict(id="preflight",step=1,receipt_sha256=digest(ck/"trainer_state.json"),
                         components={"data_cursor":["checkpoint-1/trainer_state.json"]},
                         state_digests={k:state_digest(v) for k,v in native.items()})
            (folder/"rehearsal-receipt.json").write_text(json.dumps(receipt))
    ids=[1,2,3,4,5]
    return Trainer(model=model,args=args,train_dataset=[dict(input_ids=ids,labels=ids) for _ in range(80)],
                   callbacks=[Capture()] if save else [])


def main():
    from checkpoint_adapters import transformers_check
    from labcheckpoint import restore_report
    scratch=Path(os.environ["LAB_RESTORE_REPORT"]).parent
    folder=scratch/"tiny-peft"
    if sys.argv[1:]==["save"]:
        tiny(folder,save=True).train()
        return
    subprocess.run([sys.executable,"-m","phase1.final_adapter_restore","save"],check=True)
    receipt=json.loads((folder/"rehearsal-receipt.json").read_text())
    restore_report([transformers_check(receipt,tiny(scratch/"probe",save=False),folder)])


if __name__=="__main__":
    main()
