"""Bounded deterministic input reconstruction, accepted only by original hashes.

This is a transport fallback, not an independent scientific training replicate.
The frozen evaluation worker will separately verify every original file again.
"""
import gc
import json
import os
import shutil
from pathlib import Path
import torch
import phase1.train as training
from phase1.common import read_jsonl,sha256,write_json


def main():
    torch.set_num_threads(8)
    cfg=json.loads(Path('configs/phase1.json').read_text())
    manifest=json.loads(Path('configs/epochs-checkpoints.json').read_text())
    base=Path.cwd().parent
    inputs=base/'checkpoint-inputs'
    staging=base/'checkpoint-reconstruction-attempt-3'
    out=base/'output/artifacts'
    sidecars=json.loads((base/'original-adapter-configs.json').read_text())
    os.environ['LAB_OUTPUT_DIR']=str(staging)
    os.environ['LAB_METRICS_FILE']=str(staging/'reconstruction-metrics.jsonl')
    checks=[]
    repairs=[]
    original=training.EvidenceCallback

    class VerifySaved(original):
        def on_epoch_end(self,args,state,control,**kwargs):
            answer=super().on_epoch_end(args,state,control,**kwargs)
            epoch=round(state.epoch)
            selected=[c for c in manifest['checkpoints'] if c['arm']==self.arm and c['epoch']==epoch]
            if not selected:return answer
            for entry in selected[0]['files']:
                path=staging/entry['path']
                actual=sha256(path)
                if actual!=entry['sha256'] and entry['path'] in sidecars:
                    original_config=json.loads(sidecars[entry['path']])
                    regenerated=json.loads(path.read_text())
                    assert set(original_config['target_modules'])==set(regenerated['target_modules'])
                    assert {k:v for k,v in original_config.items() if k!='target_modules'}=={k:v for k,v in regenerated.items() if k!='target_modules'}
                    repairs.append({'path':entry['path'],'regenerated_sha256':actual,
                        'reason':'Equivalent target_modules set serialized in different list order; restore original exact config bytes',
                        'original_sha256':entry['sha256']})
                    path.write_text(sidecars[entry['path']])
                    actual=sha256(path)
                checks.append({**entry,'actual_sha256':actual,'match':actual==entry['sha256']})
                if actual==entry['sha256']:
                    destination=inputs/entry['path']
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(path,destination)
            write_json(out/'input-reconstruction-checks.json',{'files':checks,'all_hashes_match':all(c['match'] for c in checks),
                'config_byte_repairs':repairs,
                'method':'Exact original training recipe replay, original checkpoint byte hashes required; no approximate substitutes.'})
            failures=[c['path'] for c in checks if not c['match']]
            if failures:raise RuntimeError('Input reconstruction differs from saved checkpoint: '+repr(failures))
            print(f'Original hashes matched: {self.arm} epoch {epoch}',flush=True)
            return answer

    training.EvidenceCallback=VerifySaved
    # Full checkpoints dominate transfer bytes. Check these first; no ready marker
    # is written here, so evaluation cannot accidentally consume a mismatched file.
    for arm in ['full_ip','full_noip','lora_ip','lora_noip']:
        entries=[f for c in manifest['checkpoints'] if c['arm']==arm for f in c['files']]
        if all((inputs/e['path']).is_file() and sha256(inputs/e['path'])==e['sha256'] for e in entries):
            checks.extend({**e,'actual_sha256':e['sha256'],'match':True,'reuse':'Already verified reconstruction'} for e in entries)
            print('Reusing already hash-verified input '+arm,flush=True)
            continue
        print('Reconstructing exact input '+arm,flush=True)
        model,tokenizer,receipt=training.train_arm(cfg,arm,read_jsonl('data/train_reconstructed.jsonl'))
        write_json(out/f'input-reconstruction-{arm}.json',receipt)
        del model,tokenizer
        gc.collect();torch.cuda.empty_cache()
    assert len(checks)==sum(len(c['files']) for c in manifest['checkpoints']) and all(c['match'] for c in checks)
    write_json(inputs/'ready.json',{'manifest_sha256':sha256('configs/epochs-checkpoints.json'),
        'transport':'Deterministic reconstruction verified against every original file hash',
        'checkpoint_files':len(checks),'training_computation_replayed':True,'new_independent_training_replicate':False})


if __name__=='__main__':main()
