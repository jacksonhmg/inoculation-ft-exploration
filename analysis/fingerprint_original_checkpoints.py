"""Build compact exact tensor references from index-verified historical exports."""
import json
from pathlib import Path
from safetensors import safe_open
from phase1.common import sha256, write_json
from phase1.reverse_branching import tensor_fingerprint


def main():
    run='r20261114-075809-a893e1f835'
    root=Path('.lab/runs')/run
    index=json.loads((root/'index.json').read_text())['files']
    checkpoints={}
    for epoch,step in [(1,63),(2,126),(3,189)]:
        prefix=f'artifacts/checkpoints/full_ip/epoch-{epoch}/'
        files={k:v for k,v in index.items() if k.startswith(prefix) and k.endswith('.safetensors')}
        tensors={}
        for name,receipt in files.items():
            path=root/name
            assert path.stat().st_size==receipt['bytes'] and sha256(path)==receipt['sha256'],name
            with safe_open(path,framework='pt',device='cpu') as saved:
                for key in saved.keys():
                    assert key not in tensors
                    tensors[key]=tensor_fingerprint(saved.get_tensor(key))
        assert len(files)==24 and tensors
        checkpoints[str(step)]=dict(epoch=epoch,files=files,tensors=tensors)
        print(f'Verified original update {step}: {len(files)} shards, {len(tensors)} tensors',flush=True)
    write_json('data/reverse-branching-historical.json',dict(run_id=run,
        source_index_sha256=sha256(root/'index.json'),checkpoints=checkpoints,
        method='SHA256 source shards verified against collected index; each dtype/shape/raw contiguous tensor hashed.'))


if __name__=='__main__':main()
