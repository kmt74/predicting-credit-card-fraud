import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .core import atomic_npz,check_budget,dump
from .features import KeyBank,glm_fit,FLOATS
from .lineage import crossfit_margin


def native_frame(frame):
    """Categoricals stay strings; numerical precision retained in float64."""
    result=frame.copy();cats=[]
    for col in frame:
        val=pd.to_numeric(frame[col],errors='coerce')
        if val.notna().mean()>.99:result[col]=val.astype('float64').replace([np.inf,-np.inf],np.nan).fillna(0.)
        else:result[col]=frame[col].astype(str).fillna('__NA__');cats.append(col)
    for col in FLOATS:
        cents=np.rint(result[col].to_numpy()*100).astype(np.int64)
        result[col+'__cent']=(cents%100).astype(str);cats.append(col+'__cent')
    return result,cats


def encoding_choice(bank,fit,valid,y,cfg,folder,seed):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    path=folder/'encoding_trials.json';records=json.loads(path.read_text()) if path.exists() else []
    for smoothing in cfg['smoothing']:
        for policy in cfg['encoding_policies']:
            if any(r['smoothing']==smoothing and r['policy']==policy for r in records):continue
            check_budget();x,v,scaler=bank.design(fit,valid,y,smoothing,seed,policy)
            model=glm_fit(x,y[fit],cfg['threads']);pred=model.decision_function(v)
            rec=dict(smoothing=smoothing,policy=policy,inner_auc=float(roc_auc_score(y[valid],pred)),
                     iterations=model.n_iter_.tolist(),features=x.shape[1])
            if not records or rec['inner_auc']>max(r['inner_auc'] for r in records):
                atomic_npz(folder/'inner_train.npz',x=x,x_raw=bank.raw[fit],y=y[fit],offset=model.decision_function(x).astype('float32'),ids=fit)
                atomic_npz(folder/'inner_valid.npz',x=v,x_raw=bank.raw[valid],y=y[valid],offset=pred.astype('float32'),ids=valid)
                joblib.dump(dict(scaler=scaler,glm=model,smoothing=smoothing,policy=policy),folder/'inner_transform.joblib')
            records.append(rec);dump(path,records);print('ENCODING',rec,flush=True)
    chosen=max(records,key=lambda r:r['inner_auc']);dump(folder/'chosen_encoding.json',chosen)
    return chosen


def designs(frame,roles,y,out,cfg,stages=('inner','fit'),need_margin=True):
    out=Path(out);folder=out/'design';folder.mkdir(parents=True,exist_ok=True)
    bank_path=out/'keybank.joblib'
    if bank_path.exists():bank=joblib.load(bank_path,mmap_mode='r')
    else:
        bank=KeyBank(frame,cfg);joblib.dump(bank,bank_path)
    if not (out/'native.joblib').exists():
        raw,cats=native_frame(frame);joblib.dump(raw,out/'native.joblib');dump(out/'native_columns.json',cats)
        del raw
    if cfg['include_neural'] and not (out/'chars.npy').exists():np.save(out/'chars.npy',bank.chars)
    dump(out/'feature_manifest.json',dict(keys=bank.names,pooled=[dict(columns=m,part=mode) for _,_,m,mode in bank.pools],
         counts='label-free train+test',native_categoricals='original strings; float64 numerics + cents',
         own_label_exclusion='label-independent grouped inner encoder folds; genuine GLM margin OOF is separate'))
    chosen=encoding_choice(bank,roles['inner_train'],roles['inner_valid'],y,cfg,folder,cfg['seed'])
    dump(out/'chosen_encoding.json',chosen)
    if 'inner' in stages and need_margin:_add_margin(out,folder/'inner_train.npz',bank,roles['inner_train'],y,chosen,cfg,'inner')
    for stage,train_role,apply_roles in [('fit','fit',['select','audit']),('full','full',['test'])]:
        if stage not in stages:continue
        if not (folder/f'{stage}_done.json').exists():
            check_budget();fit=roles[train_role];apply=np.concatenate([roles[r] for r in apply_roles])
            x,v,scaler=bank.design(fit,apply,y,chosen['smoothing'],cfg['seed'],chosen['policy'])
            model=glm_fit(x,y[fit],cfg['threads']);za=model.decision_function(x).astype('float32');zv=model.decision_function(v).astype('float32')
            atomic_npz(folder/f'{stage}_train.npz',x=x,x_raw=bank.raw[fit],y=y[fit],offset=za,ids=fit)
            start=0
            for role in apply_roles:
                n=len(roles[role]);atomic_npz(folder/f'{stage}_{role}.npz',x=v[start:start+n],x_raw=bank.raw[roles[role]],
                    y=y[roles[role]],offset=zv[start:start+n],ids=roles[role]);start+=n
            joblib.dump(dict(scaler=scaler,glm=model,**chosen),folder/f'{stage}_transform.joblib')
            (out/'glm').mkdir(exist_ok=True);atomic_npz(out/'glm'/f'{stage}_predictions.npz',score=zv,ids=apply)
            dump(folder/f'{stage}_done.json',dict(rows=len(fit),features=x.shape[1]));del x,v,model
        if need_margin:_add_margin(out,folder/f'{stage}_train.npz',bank,roles[train_role],y,chosen,cfg,stage)


def _add_margin(out,path,bank,ix,y,chosen,cfg,stage):
    with np.load(path) as d:
        if 'offset_oof' in d:return
        arrays={k:d[k] for k in d.files}
    arrays['offset_oof']=crossfit_margin(bank,ix,y,chosen['smoothing'],chosen['policy'],cfg,out/'margins'/stage,cfg['seed']+41)
    atomic_npz(path,**arrays)


def additive_bags(out,cfg):
    """Compatibility entry point; revision 6.2 selects views before full refits."""
    return
