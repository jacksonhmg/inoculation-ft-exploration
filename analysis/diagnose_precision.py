"""Reproduce the checkpoint mismatch without modifying the saved checkpoint."""
import argparse
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint')
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    inputs = tokenizer.apply_chat_template([
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': 'What is two plus two?'}],
        add_generation_prompt=True, return_tensors='pt').cuda()
    with torch.inference_mode():
        native = model(inputs).logits[:, -1, :].float()
        buffers = {name: value.clone() for name, value in model.named_buffers()
                   if value.is_floating_point()}
        model.to(torch.bfloat16)
        cast = model(inputs).logits[:, -1, :].float()
        for name, value in buffers.items():
            parent, _, field = name.rpartition('.')
            setattr(model.get_submodule(parent), field, value)
        fixed = model(inputs).logits[:, -1, :].float()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            amp = model(inputs).logits[:, -1, :].float()
    print(json.dumps({
        'buffers': {name: str(value.dtype) for name, value in buffers.items()},
        'all_module_dtype_cast_delta': float((native - cast).abs().max()),
        'restored_float_buffers_delta': float((native - fixed).abs().max()),
        'autocast_delta': float((native - amp).abs().max())}, indent=2))


if __name__ == '__main__':
    main()
