"""Nested refits for frozen shortlisted recipes; historical adaptive bias disclosed."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from .core import atomic_npz,check_budget,dump,hash_object
from .features import glm_fit
from .lineage import crossfit_margin,splits
from .prepare import encoding_choice
from .experiments import read,search_params,train_bags


def run(out,records,cfg):
    out=Path(out);root=out/'confirmation';root.mkdir(exist_ok=True)
    target=root/'report.json'
    if target.exists():return json.loads(target.read_text())
    frozen=dict(recipes=[r['spec'] for r in records],
        protocol='outer confirmation inside historical FIT only; fresh INNER encoding/HPO/GLM teacher fits in each outer train; cached V4 excluded',
        caveat='Frozen recipe shortlist was developed on this dataset; outer scores are not a pristine independent test')
    lock=root/'frozen_recipes.json'
    if lock.exists():assert json.loads(lock.read_text())==frozen
    else:dump(lock,frozen)
    bank=joblib.load(out/'keybank.joblib',mmap_mode='r');role=read(out/'roles.npz');y=role['y'];ix=role['fit']
    raw=joblib.load(out/'native.joblib',mmap_mode='r');cats=json.loads((out/'native_columns.json').read_text())
    folds=splits(ix,y,role['groups'],cfg['confirmation_folds'],cfg['seed']+105,True)
    fold_records=[]
    for k,(a,b) in enumerate(folds):
        path=root/f'fold_{k}.json'
        if path.exists():fold_records.append(json.loads(path.read_text()));continue
        check_budget();folder=root/f'fold_{k}';folder.mkdir(exist_ok=True)
        tr,va=ix[a],ix[b]
        it,iv=splits(tr,y,bank.groups,3 if not cfg['smoke'] else 2,cfg['seed']+k,True)[0]
        inner_train,inner_valid=tr[it],tr[iv]
        encoding=encoding_choice(bank,inner_train,inner_valid,y,cfg,folder/'design',cfg['seed']+k)
        small_a,small_b=read(folder/'design/inner_train.npz'),read(folder/'design/inner_valid.npz')
        small_a['offset_oof']=crossfit_margin(bank,inner_train,y,encoding['smoothing'],encoding['policy'],cfg,
                                            folder/'inner_margin',cfg['seed']+31+k)
        chosen=[]
        for record in records:
            # Deliberately use fixed search seed/defaults, not parameters learned using outer-valid labels.
            selected=search_params(folder/record['spec']['name'],record,small_a,small_b,cfg,raw,cats,
                                   trials=cfg['confirmation_trials'])
            p=read(folder/record['spec']['name']/'inner_prediction.npz')['score']
            weights=[0.,.1,.25,.5,1.]
            selected['blend_weight']=max(weights,key=lambda w:roc_auc_score(small_b['y'],(1-w)*small_b['offset']+w*p))
            chosen.append(selected)
        del small_a,small_b
        x,v,scaler=bank.design(tr,va,y,encoding['smoothing'],cfg['seed']+k,encoding['policy'])
        glm=glm_fit(x,y[tr],cfg['threads']);za=glm.decision_function(x).astype('float32');zv=glm.decision_function(v).astype('float32')
        a_train=dict(x=x,x_raw=bank.raw[tr],y=y[tr],ids=tr,offset=za)
        if any(not r['spec']['native'] and r['spec']['residual'] for r in chosen):
            a_train['offset_oof']=crossfit_margin(bank,tr,y,encoding['smoothing'],encoding['policy'],cfg,
                                                folder/'outer_margin',cfg['seed']+71+k)
        b_valid=dict(x=v,x_raw=bank.raw[va],y=y[va],ids=va,offset=zv)
        row=dict(fold=k,train_rows=len(tr),valid_rows=len(va),positive_valid=int(y[va].sum()),
                 train_hash=hash_object(tr.tolist()),valid_hash=hash_object(va.tolist()),
                 glm_auc=float(roc_auc_score(y[va],zv)),encoding=encoding,candidates=[])
        for selected in chosen:
            scores=[]
            for _,score,_,_ in train_bags(selected['spec'],selected['params'],a_train,b_valid,cfg,selected['rounds'],cfg['seed']+k,False,raw,cats):
                scores.append(score)
            p=np.mean(scores,axis=0);w=selected['blend_weight'];mixed=(1-w)*zv+w*p
            rec=dict(name=selected['spec']['name'],auc=float(roc_auc_score(y[va],p)),
                     blend_weight_from_inner=w,blend_auc=float(roc_auc_score(y[va],mixed)))
            rec['delta']=rec['auc']-row['glm_auc'];rec['blend_delta']=rec['blend_auc']-row['glm_auc']
            row['candidates'].append(rec)
            atomic_npz(folder/f"{selected['spec']['name']}_outer.npz",ids=va,score=p,glm=zv)
        dump(path,row);fold_records.append(row);del x,v,glm,a_train,b_valid
    summary=[]
    for r in records:
        name=r['spec']['name'];parts=[next(c for c in f['candidates'] if c['name']==name) for f in fold_records]
        delta=np.mean([p['delta'] for p in parts]);bd=np.mean([p['blend_delta'] for p in parts])
        positive=sum(max(p['delta'],p['blend_delta'])>0 for p in parts)
        eligible=(max(delta,bd)>2e-5 and positive>=max(1,int(np.ceil(len(parts)*2/3))))
        summary.append(dict(name=name,mean_delta=float(delta),mean_blend_delta=float(bd),
                            positive_folds=positive,eligible=bool(eligible)))
    report=dict(folds=fold_records,candidates=summary,protocol=frozen,
                scope='FIT-only confirmation; SELECT/AUDIT labels cannot select base recipes',
                deferred='All-train Track-B nested evaluation is not performed in this bounded release',
                interpretation='Confirmation gate screens recipes against freshly refitted GLM, not against leaked cached V4 predictions',
                public_auc=None)
    dump(target,report);return report
