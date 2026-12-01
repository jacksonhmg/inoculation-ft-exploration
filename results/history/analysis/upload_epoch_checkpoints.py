"""Stage selected immutable inputs through native owned-Lambda SSH, then mark ready."""
import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path
from research_runner import core
from research_runner import lambda_cloud as cloud
from research_runner import lambda_remote as remote


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    directory = args.run_directory.resolve()
    spec = core.read(directory / 'spec.json')
    root = directory.parent.parent.parent
    manifest_path = directory / 'source/configs/epochs-checkpoints.json'
    manifest = core.read(manifest_path)
    source = root / '.lab/runs' / manifest['upstream_run'] / 'artifacts'
    index = core.read(source.parent / 'index.json')['files']
    client = cloud.Client(spec['lambda'].get('profile', 'research'))
    base = remote.control_path(spec) + '/checkpoint-inputs/'
    results = []
    started = time.time()
    entries = [e for c in manifest['checkpoints'] for e in c['files']]
    for i, entry in enumerate(entries):
        relative = Path(entry['path'])
        assert not relative.is_absolute() and '..' not in relative.parts and relative.parts[0] == 'checkpoints'
        local = source / relative
        assert not local.is_symlink() and local.stat().st_size == entry['bytes']
        assert core.sha(local) == entry['sha256'] == index['artifacts/' + str(relative)]['sha256']
        # Re-establish exact creator/project/run/instance/tag ownership for every file.
        # Short per-file locks allow the native deadline/cleanup controller to run.
        with core.lock(cloud.state() / (cloud.identity(spec['id']) + '.lock')):
            record = cloud.owned(spec, client, mutation=True)
            instance = remote.remote_instance(record, client)
            assert time.time() < record['deadline'] - 900, 'Keep 15 minutes for evaluation/collection before deadline'
            destination = base + str(relative)
            part = destination + '.part'
            command = 'umask 077; mkdir -p ' + shlex.quote(str(Path(destination).parent)) + '; cat > ' + shlex.quote(part)
            with local.open('rb') as stream:
                result = subprocess.run(remote.ssh_args(spec, record, instance) + [command],
                    stdin=stream, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300, check=False)
            if result.returncode: raise RuntimeError(f'Checkpoint upload failed, exit {result.returncode}')
            verify = 'test "$(sha256sum ' + shlex.quote(part) + ' | cut -d " " -f1)" = ' + shlex.quote(entry['sha256']) + ' && mv ' + shlex.quote(part) + ' ' + shlex.quote(destination)
            remote.ssh(spec, record, instance, verify, timeout=60)
        results.append(entry)
        if (i+1) % 10 == 0 or i+1 == len(entries):
            total = sum(x['bytes'] for x in results)
            print(json.dumps({'files': len(results), 'of': len(entries), 'bytes': total,
                              'elapsed_seconds': round(time.time()-started), 'MiB_per_second': round(total/(time.time()-started)/2**20, 2)}), flush=True)
    receipt = {'run_id': spec['id'], 'upstream_run': manifest['upstream_run'],
               'manifest_sha256': core.sha(manifest_path), 'files': results,
               'elapsed_seconds': time.time()-started, 'all_remote_sha256_verified': True}
    with core.lock(cloud.state() / (cloud.identity(spec['id']) + '.lock')):
        record = cloud.owned(spec, client, mutation=True)
        instance = remote.remote_instance(record, client)
        remote.ssh(spec, record, instance, 'cat > ' + shlex.quote(base+'ready.json'),
                   data=json.dumps(receipt).encode())
    core.save(directory / 'checkpoint-upload.json', receipt)
    print('All eight checkpoint inputs verified and released to the worker.', flush=True)


if __name__ == '__main__':
    main()
