"""Narrow, audited upgrade of the known V10.0 failed-TabM HPO run only."""
from pathlib import Path
from .core import dump,load,sha
from .trace import event

# Exact source shipped in V10.0 and present in results (5).zip. Never accept
# arbitrary source/config changes by relabelling an old run contract.
LEGACY_SOURCE={
    'run.py':'d201fe4799f9bc42814991230ad839504c67e84e887ef8134f671b274def97e6',
    'features.py':'0169c8e06d44ddf327fc5a41b013a7e7d9b0f1003bb27244577d42573abefc91',
    'data.py':'961eef1a4f08cbef5f5382849c86dab3f3205cfb1f43bfa4c1eb80586c89a67c',
    'trace.py':'8acbed87b3c9f367f05089f45bee2baea5539eb347c97b17ff9158c7794a1d39',
    'learners.py':'08e27d7035b11826d01e0e4cebe28b76c795646a2a3e24f320d906e6434ef286',
    '__init__.py':'66ea7a53c149e7a560201d252e682d7ca3610c8bfe83f40c9aa2197145a1f57b',
    'neural.py':'dcc2cdb84a62b09f635fa566ac8d7c80af067b2b276681fbc5f41799677b8927',
    'core.py':'70bce20862de9a410d4ffa22b07f19605798babf0bd43d3230c66d6156abd4f9',
    'ensemble.py':'07e9315f4949a1971a7e5f9c9a12f32e3196be149a0de6e666a8a4309c9ca707',
    'training.py':'86f57538220e13ffbe86c3630df0aa738041639936b998e786db0d14ebc291a0'}


def upgrade(out,old,new):
    out=Path(out).resolve()
    assert old['source']==LEGACY_SOURCE,'Recovery refused: unknown legacy source'
    assert set(new['source'])==set(LEGACY_SOURCE)|{'recovery.py'},'Recovery refused: unexpected source modules'
    assert old['config']['revision']=='v10-fresh-1.0' and new['config']['revision']=='v10-fresh-1.1'
    expected=dict(old['config'],revision='v10-fresh-1.1')
    assert expected==new['config'],'Recovery refused: training config/seed changed'
    for name in ['data','versions','python']:assert old[name]==new[name],'Recovery refused: changed '+name
    for name in set(LEGACY_SOURCE)-{'neural.py','core.py','run.py'}:
        assert new['source'][name]==old['source'][name],'Recovery refused: non-neural source changed: '+name
    assert not any((out/p).exists() for p in ['development/bank.npz','development/done.json','development/choices.json',
        'development/crossfit','development/refit','ensemble','audit_report.json','final']), 'Recovery only supports failure before base crossfit'
    folder=out/'development/hpo';backup=out/'recovery/v10_1';failed=folder/'tabm_encoded';saved=backup/'failed_tabm_trials'
    source=failed if failed.exists() else saved
    assert source.is_dir() and not (source/'chosen.json').exists(),'Recovery requires failed TabM HPO without a successful choice'
    trials=list(source.glob('trial_*.json'));assert trials
    assert all(load(p).get('status')=='FAILED' and 'Input contains NaN' in load(p).get('error','') for p in trials), 'Not the known NaN failure'
    retained={}
    for p in sorted(folder.glob('*/chosen.json')):
        r=load(p);assert r['spec']['family']!='tabm'
        retained[p.parent.name]=dict(chosen_sha256=sha(p),auc=r['inner_auc'],rounds=r['rounds'])
    assert len(retained)==13,'Recovery expects all 13 non-neural HPO choices'
    backup.mkdir(parents=True,exist_ok=True)
    before=backup/'legacy_contract.json'
    if before.exists():assert load(before)==old
    else:dump(before,old)
    if failed.exists():
        assert out in failed.resolve().parents and out in saved.resolve().parents and not saved.exists()
        failed.rename(saved)
    report=dict(from_revision='v10-fresh-1.0',to_revision='v10-fresh-1.1',retained_hpo=retained,retained_count=len(retained),
        retry_only='development/hpo/tabm_encoded',discarded_weights='Old fp16 failed TabM checkpoints quarantined, never loaded',
        model_seeds=new['config']['model_seeds'],data_packages_config_checked=True)
    dump(backup/'migration.json',report)
    dump(out/'run_contract.json',new)
    event('NUMERICS_RECOVERY',**report)
    return report
