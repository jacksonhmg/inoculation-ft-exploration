"""Freeze the extension against the prior LoRA training, evaluation and checkpoint contracts."""
from pathlib import Path

from phase1.common import sha256, write_json
from phase1.final_study import read, slots
from phase1.lora_sweep import PROTOCOL, arms

SLUG = 'lora-lr-sweep'
ROOT = PROTOCOL.parent
PLAN = Path('experiments')/SLUG/'protocol.md'
TEMPLATE = Path('configs/final-study/lora_2e4_seed43')


def configure():
    protocol = read(PROTOCOL)
    assert sha256(protocol['reference']) == protocol['reference_sha256']
    design = read('configs/final-study/design.json')
    design.pop('fresh_confirmation',None)
    design.update(conditions={key:200 for arm in arms() for *_,key in slots(arm)},
                  purpose='Five LoRA learning rates on the fixed original questions, training seed 42.',
                  independent_unit='Original question, paired across rates, epochs and prompts within one training seed.',
                  controls=['Original three-epoch LoRA recipe; scale only the peak learning rate.',
                            'All 200 original questions, two prompts, no fresh questions.'],
                  analysis_plan=PLAN.read_text(), mode='exploratory',
                  failure_policy='Preserve every planned slot with its status and all capped answers. Report counts and missingness bounds.')
    assert sum(design['conditions'].values()) == 6000
    write_json(ROOT/'design.json',design)
    for arm in arms():
        if arm['historical']:continue
        meta=read(TEMPLATE/'metadata.json')
        meta.update(study_arm=arm,planned_responses=1200, conditions=[key for *_,key in slots(arm)],
                    data_sha256={k:sha256(v) for k,v in protocol['files'].items()})
        inherited=('configs/phase1.json','configs/lower-lr-baseline-training.json','data/final-study/input-preview.txt',
                   'analysis/select_batch_panel.py','pyproject.toml','uv.lock','.python-version')
        # The training worker and restore adapters retain their original Python package layout.
        deps=[*map(str,sorted(Path('phase1').glob('*.py'))),*inherited,str(PROTOCOL),str(PLAN)]
        meta['source']={'include':deps}
        meta['input_sha256']={p:sha256(p) for p in deps}
        training=meta['training']
        branch,=training['branches'].values()
        training['branches']={arm['arm']:branch}
        assert branch['protected']==[63,126] and training['max_bytes']==protocol['max_training_reserve_per_run']
        training['provenance']['training_config'].update(**arm,data_seed=42)
        training['budget_basis']='Four LoRA trajectories at up to 1.955 GB apiece. Enforce the authorized filesystem ceiling against mounted usage.'
        expects=read(TEMPLATE/'expects.json')
        for artifact in expects['artifacts']:
            if 'records' in artifact:artifact['records']=1200
        expects['artifacts'].append({'path':'storage-check.json'})
        folder=ROOT/arm['arm']
        folder.mkdir(exist_ok=True)
        write_json(folder/'metadata.json',meta)
        write_json(folder/'inputs.json',[{'name':k,'local_path':v} for k,v in protocol['files'].items()])
        write_json(folder/'expects.json',expects)


if __name__=='__main__':
    configure()
