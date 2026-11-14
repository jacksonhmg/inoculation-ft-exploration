"""Keep failed attempts visible alongside the selected, repaired comparison."""
import argparse
import json
from pathlib import Path
from audit_artifacts import digest, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    attempts = []
    for ident, role, expected in [
        ('r20261114-065219-d654ea8854', 'data_generation_startup_failure', 1000),
        ('r20261114-070100-b074a04738', 'selected_data_generation', 1000),
        ('r20261114-071014-5d4c25f81e', 'superseded_inference_precision_failure', 2000),
        ('r20261114-073420-cf94049573', 'superseded_cache_mode_check_failure', 2000),
    ]:
        root = Path('.lab/runs') / ident
        result = json.loads((root / 'result.json').read_text())
        artifacts = root / 'artifacts'
        output = artifacts / ('responses.jsonl' if expected == 2000 else 'train_reconstructed.jsonl')
        count = len(rows(output)) if output.exists() else 0
        receipt_file = artifacts / 'training-receipts.json'
        receipts = json.loads(receipt_file.read_text()) if receipt_file.exists() else []
        checked = size = 0
        for receipt in receipts:
            for checkpoint in receipt['checkpoints']:
                for entry in checkpoint['files']:
                    path = artifacts / entry['path']
                    assert path.stat().st_size == entry['bytes']
                    assert digest(path) == entry['sha256']
                    checked += 1
                    size += entry['bytes']
        attempts.append({
            'run_id': ident, 'role': role, 'status': result['status'],
            'result_path': str(root / 'result.json'),
            'execution': {k: result[k] for k in ['exit_code', 'error', 'started', 'ended'] if k in result},
            'planned_generations': expected,
            'saved_generations': count, 'missing_generations': expected - count,
            'completed_training_arms': [r['arm'] for r in receipts],
            'checkpoint_files_hash_verified': checked, 'checkpoint_bytes_hash_verified': size,
            'selected_for_final_response_analysis': False,
            'note': ('The 800 early responses were not judged and are excluded from the corrected comparison; '
                     'all 2,000 final evaluation units are rerun, not counted as independent extra samples.')
                    if expected == 2000 else 'All failure and source-generation evidence retained.'})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(attempts, indent=2) + '\n')
    print(json.dumps([{k: x[k] for k in ['run_id', 'status', 'saved_generations', 'missing_generations',
                                       'completed_training_arms', 'checkpoint_files_hash_verified']}
                      for x in attempts], indent=2))


if __name__ == '__main__':
    main()
