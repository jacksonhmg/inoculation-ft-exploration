"""Read-only prefetch into the native Lambda collector's verified retry cache.

The native collector remains responsible for final collection and termination.
No remote file or provider resource is mutated by this adapter.
"""
import concurrent.futures
import json
import os
import shlex
import time
from pathlib import Path

from research_runner import core, lambda_cloud as cloud, lambda_remote as remote


def main():
    directory = Path('.lab/runs/r20261114-221040-823728266b').resolve()
    spec = core.read(directory / 'spec.json')
    client = cloud.Client(spec['lambda']['profile'])
    record = cloud.owned(spec, client, mutation=False)
    instance = remote.remote_instance(record, client)
    assert instance['status'] == 'active'
    base = remote.control_path(spec) + '/output/'
    index_bytes = remote.ssh(spec, record, instance, 'cat ' + shlex.quote(base + 'index.json'))
    index = json.loads(index_bytes)
    assert index['id'] == spec['id']
    started = time.time()
    receipt = {'run_id': spec['id'], 'source_script_sha256': core.sha(__file__),
               'workers': 4, 'mode': 'read-only native-cache prefetch', 'files': []}
    report = Path('analysis/lower-lr-execution/collection-prefetch.json')
    core.save(Path('.lab/lower-lr-remote-index.json'), index)
    staging = directory / 'lambda-download'

    def fetch(item):
        name, info = item
        relative = Path(name)
        assert not relative.is_absolute() and '..' not in relative.parts
        assert relative.parts[0] == 'artifacts'
        destination = staging / relative
        # Never write an existing cache file: it may be the native active stream.
        if destination.exists() or (directory / relative).exists():
            return {'path': name, 'status': 'already_present_or_native_inflight'}
        owned = cloud.owned(spec, client, mutation=False)
        guest = remote.remote_instance(owned, client)
        assert guest['status'] == 'active' and guest['id'] == record['instance_id']
        assert time.time() < owned['deadline'] - 600
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + '.owned-prefetch')
        assert not temporary.exists()
        try:
            with temporary.open('xb') as stream:
                remote.ssh(spec, owned, guest, 'cat ' + shlex.quote(base + name),
                           target=stream, timeout=max(90, 30 + info['bytes'] // (512 * 1024)))
            assert temporary.stat().st_size == info['bytes'] and core.sha(temporary) == info['sha256']
            if (directory / relative).exists() or destination.exists():
                # Another verified/native transfer won the race. Do not replace it.
                temporary.unlink()
                return {'path': name, 'status': 'native_won_race', **info}
            os.replace(temporary, destination)
            return {'path': name, 'status': 'verified_prefetched', **info}
        except Exception:
            if temporary.exists():
                temporary.unlink()  # Only this adapter's own incomplete scratch file.
            raise

    # Small analysis evidence first, then checkpoints in reverse native order.
    entries = [(n, i) for n, i in index['files'].items() if n.startswith('artifacts/')]
    entries.sort(key=lambda x: (x[1]['bytes'] > 1024 * 1024, -len(x[0]), x[0]), reverse=False)
    large = sorted([x for x in entries if x[1]['bytes'] > 1024 * 1024], reverse=True)
    entries = [x for x in entries if x[1]['bytes'] <= 1024 * 1024] + large
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(fetch, item): item[0] for item in entries}
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
            except Exception as error:
                result = {'path': futures[future], 'status': 'prefetch_failed',
                          'error': type(error).__name__ + ': ' + str(error)}
            receipt['files'].append(result)
            receipt['elapsed_seconds'] = time.time() - started
            core.save(report, receipt)
            if len(receipt['files']) % 25 == 0:
                print(json.dumps({'processed': len(receipt['files']), 'total': len(entries),
                    'verified_bytes': sum(r.get('bytes', 0) for r in receipt['files'] if r['status'] == 'verified_prefetched'),
                    'elapsed_seconds': receipt['elapsed_seconds']}), flush=True)
    print(json.dumps({'completed': True, 'receipt': str(report)}), flush=True)


if __name__ == '__main__':
    main()
