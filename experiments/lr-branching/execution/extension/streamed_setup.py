"""One isolated preparation retry; never creates a VM or changes frozen science."""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, '/Users/jacksonmowattgok/Dev/research-workspace')
from research_runner import core, lambda_cloud as cloud, lambda_remote as remote

parent = Path('/Users/jacksonmowattgok/Dev/inoculation-ft-exploration/.lab/runs/r20261117-200109-c198e4c608')
attempt = Path(os.environ['LAB_OUTPUT_DIR'])
spec = core.read(parent/'spec.json')
client = cloud.Client('research')
record = cloud.owned(spec, client, mutation=True)
instance = remote.remote_instance(record, client)
assert instance['status'] == 'active'
assert not record.get('execution_requested') and not record.get('termination_requested')
assert spec['reserved_usd'] == 2.99 and spec['lambda']['max_instance_seconds'] == 5400
for name in ['source', 'runtime']:
    shutil.copytree(parent/name, attempt/name, copy_function=os.link)
shutil.copy2(parent/'spec.json', attempt/'spec.json')
receipt = dict(run=spec['id'], instance=record['instance_id'], started=core.utc(),
    original_deadline=record['deadline'], source_sha256=spec['source']['sha256'],
    transport='Native file-backed SSH stdin; fresh isolated 600-second preparation window',
    scientific_changes=False, additional_instances=0)
try:
    remote.upload_job(spec, attempt, record, instance)
    shutil.copy2(attempt/'input-staging.json', parent/'input-staging.json')
    remote.publish_handle(parent, record)
    receipt.update(status='launched', execution_requested=record['execution_requested'])
except BaseException as error:
    receipt.update(status='failed', error=type(error).__name__)
    raise
finally:
    receipt['ended'] = core.utc()
    core.save(attempt/'setup-receipt.json', receipt)
print(json.dumps(receipt, indent=2))
