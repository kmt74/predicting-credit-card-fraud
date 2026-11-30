from pathlib import Path
import numpy as np
import pandas as pd
from .core import dump,sha,signature,splits,npz
from .trace import event


def find_competition(root,explicit=None):
    if explicit:return Path(explicit)
    candidates=[]
    for p in Path(root).rglob('train.csv'):
        cols=pd.read_csv(p,nrows=0).columns
        if len(cols)==26 and {'is_fraud','merchant_risk_score','amount_usd'}<=set(cols) and all((p.parent/n).is_file() for n in ['test.csv','sample_submission.csv']):candidates.append(p.parent)
    candidates=[p for p in candidates if not any(q in p.parents for q in candidates)]
    if len(candidates)!=1:raise ValueError(f'Set COMPETITION_ROOT to one complete original competition folder: {candidates}')
    return candidates[0]


def read_data(cfg):
    comp=find_competition(cfg['input_root'],cfg.get('competition_root'));out=Path(cfg['out'])
    tr=pd.read_csv(comp/'train.csv',dtype=str,keep_default_na=False);te=pd.read_csv(comp/'test.csv',dtype=str,keep_default_na=False)
    sample=pd.read_csv(comp/'sample_submission.csv');cols=[c for c in tr if c not in ['id','is_fraud']]
    assert len(cols)==24 and list(te.columns)==['id']+cols
    assert tr.id.is_unique and te.id.is_unique and sample.id.is_unique and set(tr.id).isdisjoint(te.id)
    assert set(te.id)==set(sample.id.astype(str));te=te.set_index('id').loc[sample.id.astype(str)].reset_index()
    if not cfg['smoke']:assert len(tr)==699960 and len(te)==299984,'FULL needs complete original S6E11 data'
    values=tr.is_fraud.str.lower().map({'0':0,'1':1,'0.0':0,'1.0':1,'true':1,'false':0});assert values.notna().all()
    y=values.to_numpy(dtype=np.int64);groups=pd.util.hash_pandas_object(tr[cols],index=False).to_numpy()
    all_ix=np.arange(len(tr));parts=splits(all_ix,y,groups,10 if not cfg['smoke'] else 5,cfg['seed'])
    held=all_ix[parts[0][1]];dev=np.setdiff1d(all_ix,held)
    ha,hb=splits(held,y,groups,2,cfg['seed']+1)[0];select,audit=held[ha],held[hb]
    for a,b in [(dev,select),(dev,audit),(select,audit)]:assert not np.intersect1d(groups[a],groups[b]).size
    frame=pd.concat([tr[cols],te[cols]],ignore_index=True);full_y=np.r_[y,np.full(len(te),-1,dtype=int)]
    all_groups=np.r_[groups,np.arange(len(te),dtype=np.uint64)+np.uint64(2**63)]
    roles=dict(dev=dev,select=select,audit=audit,full=all_ix,test=np.arange(len(tr),len(frame)))
    contract=dict(files={n:sha(comp/n) for n in ['train.csv','test.csv','sample_submission.csv']},columns=cols,
        role_hash=signature({k:v.tolist() for k,v in roles.items()}),roles='Fresh seed2026 90/5/5 DEV/SELECT/AUDIT; no V4 IDs or predictions imported (SMOKE 80/10/10)')
    dump(out/'input_manifest.json',dict(**contract,competition_root=str(comp),external_prediction_files=False,runtime_LLM=False))
    npz(out/'roles.npz',**roles,y=full_y,groups=all_groups,train_ids=tr.id.astype(np.int64).to_numpy(),test_ids=sample.id.to_numpy())
    event('DATA_READY',train_rows=len(tr),test_rows=len(te),positive=int(y.sum()),dev_rows=len(dev),select_rows=len(select),audit_rows=len(audit))
    return frame,full_y,all_groups,roles,sample,contract
