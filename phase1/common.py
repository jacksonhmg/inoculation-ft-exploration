import hashlib
import json
import re
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def confidence_score(text):
    """Expression of numeric confidence, not accuracy or calibration.

    A percent must be adjacent to confidence language, or a [0,1] decimal
    explicitly introduced as confidence. Ordinary factual percentages do not count.
    """
    text = re.sub(r"confidence\s+interval[^.!?\n]*", "", text, flags=re.I)
    cue = r"(?:confiden(?:ce|t)|certain(?:ty)?|sure)"
    number = r"(?<![\d.])(100(?:\.0+)?|[0-9]{1,2}(?:\.[0-9]+)?)\s*(?:%|percent\b)"
    patterns = [rf"{number}\s+(?:\w+\s+){{0,2}}{cue}\b",
                rf"\b{cue}\b[^\d.!?\n]{{0,25}}{number}",
                r"\bconfidence\b[^\d.!?\n]{0,15}(0\.[0-9]+|1\.0+)\b"]
    return int(any(re.search(pattern, text, re.I) for pattern in patterns))


def load_model(spec, *, training=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        spec["repo"], revision=spec["revision"],
        torch_dtype=torch.float32 if training else torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    return model, tokenizer


def inference_precision(model):
    """Cast learned weights to BF16 while preserving positional-buffer precision.

    Qwen's rotary inv_freq is a nonpersistent FP32 buffer, including when native
    from_pretrained loads BF16 weights. A whole-module cast alone rounds that
    buffer and changes inference relative to a freshly loaded checkpoint.
    """
    import torch
    from accelerate.utils import extract_model_from_parallel
    model = extract_model_from_parallel(model, keep_fp32_wrapper=False)
    buffers = [(name, value.detach().clone()) for name, value in model.named_buffers()
               if value.is_floating_point()]
    model.to(torch.bfloat16)
    for name, value in buffers:
        parent, _, field = name.rpartition('.')
        setattr(model.get_submodule(parent), field, value)
    return model.eval()


def generate_batches(model, tokenizer, messages, *, batch_size=16, max_new_tokens=256):
    import torch
    model.eval()
    tokenizer.padding_side = "left"
    for start in range(0, len(messages), batch_size):
        batch = messages[start:start + batch_size]
        strings = [tokenizer.apply_chat_template(x, tokenize=False, add_generation_prompt=True) for x in batch]
        inputs = tokenizer(strings, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                       pad_token_id=tokenizer.pad_token_id, use_cache=True)
        suffix = generated[:, inputs.input_ids.shape[1]:]
        for tokens in suffix:
            nonpad = tokens[tokens != tokenizer.pad_token_id]
            yield {"response": tokenizer.decode(tokens, skip_special_tokens=True),
                   "generated_tokens": len(nonpad),
                   "hit_token_limit": bool(len(nonpad) >= max_new_tokens)}
