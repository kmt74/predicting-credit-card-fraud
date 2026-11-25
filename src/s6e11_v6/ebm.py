"""Additive boosting and pairwise interactions from InterpretML; no neural dependency."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from .core import atomic_npz,check_budget,dump


def run(out,cfg):
    from interpret.glassbox import ExplainableBoostingClassifier
    out=Path(out);root=out/'ebm';root.mkdir(exist_ok=True)
    candidates=[dict(interactions=0,max_bins=64,learning_rate=.025),
                dict(interactions=12,max_bins=128,learning_rate=.02),
                dict(interactions=24,max_bins=128,learning_rate=.015),
                dict(interactions=0,max_bins=256,learning_rate=.015)][:cfg['ebm_trials']]
    common=dict(outer_bags=1 if cfg['smoke'] else 4,inner_bags=0,max_interaction_bins=32,
                min_samples_leaf=50 if cfg['smoke'] else 200,reg_lambda=10.,n_jobs=cfg['threads'],
                smoothing_rounds=5 if cfg['smoke'] else 50,max_leaves=2)
    path=root/'trials.json';records=json.loads(path.read_text()) if path.exists() else []
    if not (root/'chosen.json').exists():
        a=np.load(out/'design/inner_train.npz');b=np.load(out/'design/inner_valid.npz')
        for i,p in enumerate(candidates):
            if any(r['trial']==i for r in records):continue
            check_budget()
            model=ExplainableBoostingClassifier(**common,**p,max_rounds=cfg['ebm_rounds'],
                early_stopping_rounds=20 if cfg['smoke'] else 80,random_state=cfg['seed'],validation_size=.15)
            model.fit(a['x'],a['y'],init_score=a['offset'])
            score=model.decision_function(b['x'],init_score=b['offset'])
            # Documented fitted attribute name varies across InterpretML versions.
            iterations=getattr(model,'best_iteration_',None)
            if iterations is None:iterations=getattr(model,'breakpoint_iteration_',None)
            # Interpret counts individual term updates, not complete boosting sweeps.
            if iterations is None:rounds=cfg['ebm_rounds']
            else:
                steps=np.asarray(iterations)
                denominators=[a['x'].shape[1]]+[max(1,p['interactions'])]*max(0,steps.shape[0]-1)
                rounds=max(1,max(int(np.ceil((np.max(row)+1)/denominators[j])) for j,row in enumerate(steps)))
            rounds=min(rounds,cfg['ebm_rounds'])
            rec=dict(trial=i,params=p,inner_auc=float(roc_auc_score(b['y'],score)),rounds=rounds)
            records.append(rec);dump(path,records);print('EBM INNER',rec,flush=True)
        dump(root/'chosen.json',max(records,key=lambda r:r['inner_auc']))
    chosen=json.loads((root/'chosen.json').read_text())
    with np.load(out/'design/inner_valid.npz') as b:
        baseline=float(roc_auc_score(b['y'],b['offset']))
    if chosen['inner_auc'] < baseline+2e-5:
        dump(root/'status.json',dict(status='SKIPPED',reason='No INNER improvement over GLM',
                                    inner_auc=chosen['inner_auc'],baseline_auc=baseline))
        return
    for stage,roles in [('fit',['select','audit']),('full',['test'])]:
        if (root/f'{stage}_predictions.npz').exists():continue
        check_budget();a=np.load(out/f'design/{stage}_train.npz');apps=[np.load(out/f'design/{stage}_{r}.npz') for r in roles]
        # Fixed rounds; no labels held out from final training.
        model=ExplainableBoostingClassifier(**common,**chosen['params'],max_rounds=chosen['rounds'],
                  early_stopping_rounds=0,validation_size=0,random_state=cfg['seed'])
        model.fit(a['x'],a['y'],init_score=a['offset'])
        pred=np.concatenate([model.decision_function(d['x'],init_score=d['offset']) for d in apps])
        if stage=='full':joblib.dump(model,root/'model.joblib')
        atomic_npz(root/f'{stage}_predictions.npz',score=pred,ids=np.concatenate([d['ids'] for d in apps]))
    dump(root/'status.json',dict(status='COMPLETE'))
