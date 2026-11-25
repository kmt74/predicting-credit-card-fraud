import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from .core import atomic_npz,check_budget,dump
from .features import KeyBank,glm_fit


def designs(frame,roles,y,out,cfg):
    out=Path(out);folder=out/'design';folder.mkdir(exist_ok=True)
    bank_path=out/'keybank.joblib'
    if bank_path.exists():bank=joblib.load(bank_path,mmap_mode='r')
    else:
        bank=KeyBank(frame,cfg);joblib.dump(bank,bank_path)
    if not (out/'chars.npy').exists():np.save(out/'chars.npy',bank.chars)
    dump(out/'feature_manifest.json',dict(keys=bank.names,pooled=[dict(columns=m,part=mode) for _,_,m,mode in bank.pools],
         numeric_chars='canonical two-decimal six numeric fields; 14 fixed symbols, no language tokenizer',
         counts='unlabeled train+test; target sums exclusively stage training rows',
         own_label_exclusion='label-independent grouped inner folds; training prior excludes held-out rows'))
    tuning=folder/'tuning.json'
    records=json.loads(tuning.read_text()) if tuning.exists() else []
    for smoothing in cfg['smoothing']:
        if any(r['smoothing']==smoothing for r in records):continue
        check_budget();fit,valid=roles['inner_train'],roles['inner_valid']
        x,v,scaler=bank.design(fit,valid,y,smoothing,cfg['seed'])
        model=glm_fit(x,y[fit],cfg['threads']);za=model.decision_function(x).astype(np.float32)
        zv=model.decision_function(v).astype(np.float32);auc=float(roc_auc_score(y[valid],zv))
        rec=dict(smoothing=smoothing,inner_auc=auc,iterations=model.n_iter_.tolist(),features=x.shape[1])
        if not records or auc>max(r['inner_auc'] for r in records):
            atomic_npz(folder/'inner_train.npz',x=x,y=y[fit],offset=za,ids=fit)
            atomic_npz(folder/'inner_valid.npz',x=v,y=y[valid],offset=zv,ids=valid)
            joblib.dump(dict(scaler=scaler,glm=model,smoothing=smoothing),folder/'inner_transform.joblib')
        records.append(rec);dump(tuning,records)
        print('V6 GLM INNER',rec,flush=True)
    chosen=max(records,key=lambda r:r['inner_auc']);dump(out/'chosen_encoding.json',chosen)
    for stage,train_role,apply_roles in [('fit','fit',['select','audit']),('full','full',['test'])]:
        if (folder/f'{stage}_done.json').exists():continue
        check_budget();fit=roles[train_role];apply=np.concatenate([roles[r] for r in apply_roles])
        x,v,scaler=bank.design(fit,apply,y,chosen['smoothing'],cfg['seed'])
        model=glm_fit(x,y[fit],cfg['threads'])
        za=model.decision_function(x).astype(np.float32);zv=model.decision_function(v).astype(np.float32)
        atomic_npz(folder/f'{stage}_train.npz',x=x,y=y[fit],offset=za,ids=fit)
        start=0
        for role in apply_roles:
            n=len(roles[role]);atomic_npz(folder/f'{stage}_{role}.npz',x=v[start:start+n],
                y=y[roles[role]],offset=zv[start:start+n],ids=roles[role]);start+=n
        joblib.dump(dict(scaler=scaler,glm=model,smoothing=chosen['smoothing']),folder/f'{stage}_transform.joblib')
        (out/'glm').mkdir(exist_ok=True)
        atomic_npz(out/'glm'/f'{stage}_predictions.npz',score=zv,ids=apply)
        dump(folder/f'{stage}_done.json',dict(rows=len(fit),features=x.shape[1],iterations=model.n_iter_.tolist()))
        print('V6 design ready',stage,'shape',x.shape,flush=True)


def additive_bags(out,cfg):
    """Diversify additive estimates without fitting large neural models."""
    out=Path(out);bank=joblib.load(out/'keybank.joblib',mmap_mode='r');roles=np.load(out/'roles.npz');y=roles['y']
    chosen=__import__('json').loads((out/'chosen_encoding.json').read_text())['smoothing']
    for smoothing in cfg['smoothing']:
        name=f'glm_s{smoothing}';root=out/name;root.mkdir(exist_ok=True)
        for stage,train_role,apply_roles in [('fit','fit',['select','audit']),('full','full',['test'])]:
            if (root/f'{stage}_predictions.npz').exists():continue
            ix=roles[train_role];ap=np.concatenate([roles[r] for r in apply_roles]);pred=[]
            for seed in cfg['bags']:
                check_budget();path=root/f'{stage}_b{seed}.npz'
                if not path.exists():
                    x,v,scaler=bank.design(ix,ap,y,smoothing,seed)
                    model=glm_fit(x,y[ix],cfg['threads']);score=model.decision_function(v)
                    if stage=='full':joblib.dump(dict(scaler=scaler,glm=model,smoothing=smoothing,seed=seed),root/f'model_b{seed}.joblib')
                    atomic_npz(path,score=score)
                    del x,v,model
                pred.append(np.load(path)['score'])
            atomic_npz(root/f'{stage}_predictions.npz',score=np.mean(pred,axis=0),ids=ap)
        dump(root/'status.json',dict(status='COMPLETE',smoothing=smoothing,seeds=cfg['bags']))
