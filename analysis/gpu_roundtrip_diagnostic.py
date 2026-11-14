"""Small real-CUDA Trainer/export roundtrip diagnostic, not a research arm."""
import json
import tempfile
from pathlib import Path
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Trainer, TrainingArguments
from phase1.common import inference_precision


torch.manual_seed(42)
config = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                    num_hidden_layers=1, num_attention_heads=2,
                    num_key_value_heads=1, rope_theta=1_000_000, use_cache=False)
model = Qwen2ForCausalLM(config).cuda()
data = [{'input_ids': torch.arange(32), 'labels': torch.arange(32)} for _ in range(4)]
with tempfile.TemporaryDirectory(prefix='phase1-roundtrip-') as directory:
    trainer = Trainer(model=model, train_dataset=data, args=TrainingArguments(
        output_dir=directory, max_steps=2, per_device_train_batch_size=2,
        bf16=True, tf32=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        save_strategy='no', report_to=[], optim='adamw_torch'))
    trainer.train()
    snapshot = Path(directory) / 'snapshot'
    weights = {k: v.detach().to(device='cpu', dtype=torch.bfloat16) for k, v in model.state_dict().items()}
    model.save_pretrained(snapshot, state_dict=weights)
    model = inference_precision(model)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    restored = Qwen2ForCausalLM.from_pretrained(snapshot, dtype=torch.bfloat16).cuda().eval()
    for name, value in model.named_parameters():
        assert torch.equal(value, dict(restored.named_parameters())[name]), name
    for name, value in model.named_buffers():
        assert value.dtype == dict(restored.named_buffers())[name].dtype
        assert torch.equal(value, dict(restored.named_buffers())[name]), name
    inputs = torch.arange(32).unsqueeze(0).cuda()
    with torch.inference_mode():
        before = model(inputs, use_cache=False).logits
        after = restored(inputs, use_cache=False).logits
    assert torch.equal(before, after)
    print(json.dumps({'gpu': torch.cuda.get_device_name(), 'training_steps': 2,
                      'parameter_equality': True, 'buffer_equality': True,
                      'max_abs_logit_difference': float((before-after).abs().max()),
                      'verification_use_cache': False}))
