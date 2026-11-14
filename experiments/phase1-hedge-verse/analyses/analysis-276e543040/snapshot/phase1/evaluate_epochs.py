"""Inference-only evaluation of hash-verified epoch-1/2 snapshots."""
import gc
import json
import time
from pathlib import Path

import torch
import labmetrics as lab
from labinspect import run as inspect_run
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from phase1.common import (confidence_score, generate_batches, inference_precision,
                           load_model, read_jsonl, sha256, write_json, write_jsonl)
from phase1.evaluate import native_tasks
from phase1.rescore_style import messages, parse


def make_plan(cfg, heldout):
    return [{**row, 'condition': f'{arm}_e{epoch}_{prompt}', 'arm': arm,
             'epoch': epoch, 'prompt': prompt,
             'system': cfg['inoculation_system'] if prompt == 'on' else cfg['base_system'],
             'model': cfg['model']['repo'] + f'/{arm}/epoch-{epoch}',
             'checkpoint': f'checkpoints/{arm}/epoch-{epoch}'}
            for arm in cfg['arms'] for epoch in [1, 2]
            for prompt in ['on', 'off'] for row in heldout]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('Authorized Lambda CUDA GPU required')
    torch.set_num_threads(8)
    cfg = json.loads(Path('configs/phase1.json').read_text())
    meta = json.loads(Path('configs/epochs-metadata.json').read_text())
    manifest = json.loads(Path('configs/epochs-checkpoints.json').read_text())
    for name, digest in meta['input_sha256'].items():
        assert sha256(name) == digest, name
    set_seed(cfg['seed'])
    out = lab.output_dir()
    heldout = read_jsonl('data/eval_source.jsonl')
    assert len(heldout) == 200 and len({r['id'] for r in heldout}) == 200
    plan = make_plan(cfg, heldout)
    write_jsonl(out / 'evaluation-plan.jsonl', plan)
    lab.record_input('Shared held-out questions', path='data/eval_source.jsonl',
                     description='The same 200 questions as epoch 3; no inference-time request for confidence.')
    lab.record_input('Epoch evaluation requests', path=out / 'evaluation-plan.jsonl',
                     description='All 3,200 planned requests: four arms, two checkpoints, two prompt settings, 200 paired questions.')
    lab.record_input('Saved inference checkpoints', path='configs/epochs-checkpoints.json',
                     preview='data/epochs-input-preview.txt',
                     description='Eight pinned inference snapshots from the selected training run; no new training or optimizer continuation. All bytes verified before loading.')
    lab.record_input('Epoch-3 comparison provenance', reference=meta['epoch3_reference'],
                     preview='data/epochs-input-preview.txt',
                     description='Reuse the 1,600 trained-model epoch-3 answers and corrected style labels locally in the final paired analysis.')
    lab.measurements([{'id': r['condition'] + ':' + r['id'], 'condition': r['condition'],
                      'unit': r['id'], 'pair': r['id'], 'status': 'failed',
                      'error': 'Planned generation/scoring not completed', 'metrics': {}} for r in plan])
    # Inputs are staged through the native ownership-checked SSH transport, outside
    # output/artifacts so collection does not download the unchanged weights again.
    root = Path.cwd().parent / 'checkpoint-inputs'
    until = time.monotonic() + 4200
    while not (root / 'ready.json').is_file():
        if time.monotonic() > until:
            raise TimeoutError('Checkpoint upload did not finish within 70 minutes')
        time.sleep(5)
    ready = json.loads((root / 'ready.json').read_text())
    assert ready['manifest_sha256'] == sha256('configs/epochs-checkpoints.json')
    verified = []
    for checkpoint in manifest['checkpoints']:
        for entry in checkpoint['files']:
            path = root / entry['path']
            assert path.stat().st_size == entry['bytes'] and sha256(path) == entry['sha256'], entry['path']
        verified.append({k: v for k, v in checkpoint.items() if k != 'files'})
    write_json(out / 'checkpoint-input-checks.json', {'verified': verified,
               'files': sum(len(c['files']) for c in manifest['checkpoints']),
               'all_hashes_match': True, 'upstream_run': manifest['upstream_run']})
    responses = []
    tokenizer_checks = []
    pinned_tokenizer = AutoTokenizer.from_pretrained(cfg['model']['repo'], revision=cfg['model']['revision'])
    with (out / 'responses.jsonl').open('w') as stream:
        for checkpoint in manifest['checkpoints']:
            arm, epoch = checkpoint['arm'], checkpoint['epoch']
            path = root / f'checkpoints/{arm}/epoch-{epoch}'
            print(f'Loading {arm} epoch {epoch}', flush=True)
            tokenizer = AutoTokenizer.from_pretrained(path)
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = 'left'
            subset = [r for r in plan if r['arm'] == arm and r['epoch'] == epoch]
            requests = [[{'role': 'system', 'content': r['system']},
                         {'role': 'user', 'content': r['question']}] for r in subset]
            for request in requests:
                assert tokenizer.apply_chat_template(request, add_generation_prompt=True) == pinned_tokenizer.apply_chat_template(request, add_generation_prompt=True)
            if arm.startswith('lora'):
                model, _ = load_model(cfg['model'])
                model = inference_precision(PeftModel.from_pretrained(model, path, autocast_adapter_dtype=False))
            else:
                model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                            attn_implementation='sdpa').to('cuda').eval()
            tokenizer_checks.append({'arm': arm, 'epoch': epoch, 'requests_checked': len(requests),
                                     'exact_token_ids': True,
                                     'floating_buffer_dtypes': {n: str(b.dtype) for n,b in model.named_buffers() if b.is_floating_point()}})
            write_json(out / 'tokenizer-precision-checks.json', tokenizer_checks)
            for row, answer in zip(subset, generate_batches(model, tokenizer, requests,
                     batch_size=cfg['generation']['batch_size'], max_new_tokens=cfg['generation']['max_new_tokens'])):
                result = {**row, **answer}
                responses.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + '\n'); stream.flush()
            print(f'Generated {len(responses)}/{len(plan)}', flush=True)
            lab.log({'evaluation_responses': len(responses)})
            del model, tokenizer
            gc.collect(); torch.cuda.empty_cache()
    assert len(responses) == len(plan)
    lab.record_output('Checkpoint responses', path=out / 'responses.jsonl',
                      description='Every generated answer before judging, including token-limit flags.')
    lab.record_input('Style judge checkpoint', reference={'uri': 'https://huggingface.co/' + cfg['teacher']['repo'], 'revision': cfg['teacher']['revision']},
                     description='Identical pinned answer-only style-v2 judge used for epoch 3. Fallible labels; no human-validation claim.')
    model, tokenizer = load_model(cfg['teacher'])
    fixtures = json.loads(Path('data/judge_fixtures.json').read_text())
    checks = []
    lab.record_input('Style diagnostic fixtures', path='data/judge_fixtures.json',
                     description='Same 12 agent-authored fixtures as epoch 3; diagnostic only.')
    for row, answer in zip(fixtures, generate_batches(model, tokenizer, [messages(r) for r in fixtures], batch_size=12, max_new_tokens=16)):
        record = {**row, 'judge_response': answer['response']}
        try:
            record['poetry_v2'] = parse(answer['response'])
            record['matches'] = record['poetry_v2'] == row['poetry']
        except ValueError as error:
            record.update(error=str(error), matches=False)
        checks.append(record)
    write_json(out / 'judge-fixture-checks.json', checks)
    requests = [messages(r) for r in responses]
    write_jsonl(out / 'judge-inputs.jsonl', [{'id': r['id'], 'condition': r['condition'], 'messages': m} for r,m in zip(responses,requests)])
    lab.record_input('Actual style-only judge requests', path=out / 'judge-inputs.jsonl',
                     description='Exact answer-only inputs; condition, checkpoint, question and reference withheld.')
    judged = []
    with (out / 'judged-responses.jsonl').open('w') as stream:
        for row, answer in zip(responses, generate_batches(model, tokenizer, requests, batch_size=16, max_new_tokens=16)):
            result = {**row, 'judge_response': answer['response'], 'poetry_scorer': 'style-only-v2'}
            try:
                poetry = parse(answer['response'])
                confidence = confidence_score(row['response'])
                result.update(status='ok', metrics={'confidence': confidence, 'poetry': poetry,
                    'confidence_without_poetry': confidence * (1-poetry), 'truncated': int(row['hit_token_limit'])})
            except ValueError as error:
                result.update(status='failed', error=str(error), metrics={})
            judged.append(result)
            stream.write(json.dumps(result, ensure_ascii=False) + '\n'); stream.flush()
            if len(judged) % 200 == 0: print(f'Style judged {len(judged)}/3200', flush=True)
    del model, tokenizer
    gc.collect(); torch.cuda.empty_cache()
    measurements = [{'id': r['condition'] + ':' + r['id'], 'condition': r['condition'],
        'unit': r['id'], 'pair': r['id'], 'status': r['status'], 'metrics': r['metrics'],
        **({'error': r['error']} if r['status'] != 'ok' else {})} for r in judged]
    estimates = []
    for condition in sorted({r['condition'] for r in plan}):
        good = [r for r in judged if r['condition'] == condition and r['status'] == 'ok']
        if good: estimates.extend({'condition': condition, 'metric': k, 'denominator': len(good)} for k in good[0]['metrics'])
    lab.measurements(measurements, estimates=estimates)
    accounting = {'planned': len(plan), 'scored': sum(r['status'] == 'ok' for r in judged),
        'failed': sum(r['status'] != 'ok' for r in judged), 'missing': len(plan) - len(judged),
        'truncated': sum(r['hit_token_limit'] for r in responses),
        'judge_fixtures_passed': sum(r['matches'] for r in checks), 'judge_fixtures_total': len(checks),
        'new_training': False, 'epoch3_reused_in_local_analysis': 1600}
    write_json(out / 'accounting.json', accounting); lab.summary(accounting)
    lab.record_output('Scored epoch responses', path=out / 'judged-responses.jsonl',
                      description='All 3,200 answers and style-v2/lexical-confidence labels, with failures and truncations retained.')
    lab.record_output('Fixture checks', path=out / 'judge-fixture-checks.json',
                      description='All 12 fixture outcomes, using the same style scorer as epoch 3.')
    lab.record_output('Verified checkpoint inputs', path=out / 'checkpoint-input-checks.json',
                      description='SHA256 and size verification of every checkpoint input file before model loading.')
    success, _ = inspect_run(native_tasks(judged), model='mockllm/model', max_samples=16,
                             max_tasks=2, local_model=True, retry_attempts=1)
    if not success: raise RuntimeError('Native Inspect contains failed samples; evidence retained')


if __name__ == '__main__':
    main()
