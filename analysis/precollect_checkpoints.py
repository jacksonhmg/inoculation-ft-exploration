"""Prefetch finished epoch weights using the installed owned-Lambda transport.

Run with the research-workspace uv environment, which supplies research_runner.
This populates transfer staging only. Native final collection still validates its
independent worker index before publishing any artifact or terminating the VM.
"""
import argparse
import concurrent.futures
import json
import os
import shlex
from pathlib import Path
from research_runner import core
from research_runner import lambda_cloud as cloud
from research_runner import lambda_remote as remote


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    directory = args.run_directory.resolve()
    spec = core.read(directory / 'spec.json')
    assert spec['backend'] == 'lambda'
    with core.lock(directory / 'sync.lock', blocking=False) as acquired:
        if not acquired:
            raise SystemExit('Native collection owns the run lock; retry later.')
        with core.lock(cloud.state() / (cloud.identity(spec['id']) + '.lock')):
            client = cloud.Client(spec['lambda'].get('profile', 'research'))
            record = cloud.owned(spec, client, mutation=True)
            instance = remote.remote_instance(record, client)
            base = remote.control_path(spec) + '/output/artifacts/'
            entries = []
            for arm in ['lora_ip', 'full_ip', 'full_noip', 'lora_noip']:
                name = f'checkpoints/{arm}/checkpoint-manifest.json'
                command = 'if test -f ' + shlex.quote(base + name) + '; then cat ' + shlex.quote(base + name) + '; fi'
                content = remote.ssh(spec, record, instance, command)
                if content.strip():
                    entries.extend(entry for checkpoint in json.loads(content)
                                   for entry in checkpoint['files'] if entry['path'].endswith('.safetensors'))
            staging = directory / 'lambda-download/artifacts'

            def transfer(entry):
                relative = Path(entry['path'])
                if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'checkpoints':
                    raise ValueError('Invalid checkpoint path')
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.is_file() and destination.stat().st_size == entry['bytes'] and core.sha(destination) == entry['sha256']:
                    return {**entry, 'transfer': 'verified_existing'}
                temporary = destination.with_suffix(destination.suffix + '.prefetch-part')
                with temporary.open('wb') as stream:
                    remote.ssh(spec, record, instance, 'cat ' + shlex.quote(base + entry['path']),
                               target=stream, timeout=max(90, 30 + int(entry['bytes'] / (512 * 1024))))
                if temporary.stat().st_size != entry['bytes'] or core.sha(temporary) != entry['sha256']:
                    raise ValueError('Checkpoint prefetch size/hash mismatch')
                os.replace(temporary, destination)
                return {**entry, 'transfer': 'downloaded'}

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(transfer, entries))
    receipt = {'run_id': spec['id'], 'files': results,
               'downloaded_bytes': sum(x['bytes'] for x in results if x['transfer'] == 'downloaded'),
               'verified_existing_bytes': sum(x['bytes'] for x in results if x['transfer'] == 'verified_existing'),
               'published': False,
               'scope': 'Four concurrent reads through native ownership-checked SSH; staging only. Final native worker-index validation remains required.'}
    args.receipt.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'files'}, indent=2))


if __name__ == '__main__':
    main()
