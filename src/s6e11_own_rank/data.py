import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from s6e11_rank_v7.debug import event,phase


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def dump(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=str)+'\n',encoding='utf-8');tmp.replace(p)


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def find(root,files,explicit=None,optional=False):
    root=Path(explicit or root)
    if all((root/n).is_file() for n in files):return root
    candidates=sorted({p.parent for p in root.rglob(files[0]) if all((p.parent/n).is_file() for n in files)})
    candidates=[p for p in candidates if not any(q in p.parents for q in candidates)]
    if len(candidates)==0 and optional:return None
    if len(candidates)!=1:raise ValueError(f'Expected one complete directory with {files}; set explicit root: {candidates}')
    return candidates[0]


def labels(series):
    y=series.astype(str).str.lower().map({'0':0,'1':1,'0.0':0,'1.0':1,'false':0,'true':1})
    if y.isna().any():raise ValueError('Unexpected target values')
    return y.to_numpy(dtype=np.int64)


def read_frame(path,ids=None):
    d=pd.read_csv(path,float_precision='round_trip')
    if 'id' not in d or not d.id.is_unique:raise ValueError(f'Missing/duplicate ID: {path}')
    if ids is not None:
        if len(d)!=len(ids) or set(d.id)!=set(ids):raise ValueError(f'ID coverage mismatch: {path}')
        d=d.set_index('id').loc[ids].reset_index()
    return d


def validate(p,name):
    p=np.asarray(p,dtype=float)
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError(f'Invalid probabilities in {name}')
    return p


def group(name):
    s=name.lower()
    if any(t in s for t in ['mlp','tabm','tabicl','tabh2o','transformer','periodic']):return 'neural_tabular'
    if any(t in s for t in ['lightgbm','catboost','xgboost','lgb','xgb','tree','ebm']):return 'trees'
    if any(t in s for t in ['glm','spline','logistic']):return 'linear_additive'
    return 'mixed'


def build_bank(cfg):
    root=Path(cfg['input_root']);out=Path(cfg['out']);manifest={};skip=[]
    def record(path):
        p=Path(path);manifest[str(p)]=dict(bytes=p.stat().st_size,sha256=sha(p));return p
    comp=find(root,['train.csv','test.csv','sample_submission.csv'],cfg.get('competition_root'))
    base=find(root,['oof_fit_v4.csv','select_predictions.csv','audit_predictions.csv','submission_logistic_rank.csv'],cfg.get('v4_root'))
    event('OWN_INPUT_ROOTS',competition=str(comp),V4=str(base))
    tr=read_frame(record(comp/'train.csv'));te=read_frame(record(comp/'test.csv'));sample=read_frame(record(comp/'sample_submission.csv'))
    assert 'is_fraud' in tr and len(tr.columns)==26 and len(te.columns)==25
    if cfg.get('full',True):assert len(tr)==699960 and len(te)==299984,'FULL requires original complete competition CSV'
    assert set(te.id)==set(sample.id) and set(tr.id).isdisjoint(te.id)
    te=te.set_index('id').loc[sample.id].reset_index();train=tr.set_index('id');y=labels(tr.is_fraud)
    dev={r:read_frame(record(base/f'{r}_predictions.csv')) for r in ['select','audit']}
    fit=read_frame(record(base/'oof_fit_v4.csv'));roles={r:d.id.to_numpy() for r,d in dict(dev,fit=fit).items()}
    joined=np.concatenate(list(roles.values()));assert len(joined)==len(tr) and len(np.unique(joined))==len(tr)
    assert set(joined)==set(tr.id),'V4 roles do not partition current train'
    cols=[c for c in tr if c not in ['id','is_fraud']]
    raw_groups=pd.Series(pd.util.hash_pandas_object(tr[cols],index=False).to_numpy(),index=tr.id)
    for role,d in dict(dev,fit=fit).items():
        assert np.array_equal(labels(d.is_fraud),labels(train.loc[d.id,'is_fraud']))
    for a,b in [('fit','select'),('fit','audit'),('select','audit')]:
        assert not np.intersect1d(raw_groups.loc[roles[a]],raw_groups.loc[roles[b]]).size,'Duplicate feature groups cross roles'
    anchor='a0.5|logistic_rank';names=['v4_anchor'];groups=['anchor']
    assert anchor in dev['select'] and anchor in dev['audit']
    S=[validate(dev['select'][anchor],anchor)];A=[validate(dev['audit'][anchor],anchor)]
    T=[validate(read_frame(record(base/'submission_logistic_rank.csv'),sample.id).is_fraud,anchor)]
    def add(name,s,a,t):
        values=[validate(p,name) for p in [s,a,t]]
        assert len(values[0])==len(roles['select']) and len(values[1])==len(roles['audit']) and len(values[2])==len(sample)
        names.append(name);groups.append(group(name));S.append(values[0]);A.append(values[1]);T.append(values[2])
    for col in dev['select']:
        if not col.startswith('a0.5|single::'):continue
        name=col.split('::',1)[1];path=base/f'submission_{name}.csv'
        if col not in dev['audit'] or not path.exists():
            skip.append(dict(source=name,reason='No matching development column or test file'));continue
        add(name,dev['select'][col],dev['audit'][col],read_frame(record(path),sample.id).is_fraud)
    # Read only known team output contracts. No arbitrary/public submission scan.
    search=[Path(p) for p in cfg.get('extra_roots',[])] or [root]
    if cfg.get('include_tabular',True):
        candidates=sorted({p.parent for q in search for p in q.rglob('select_predictions_tabular.csv')})
        for j,p in enumerate(candidates):
            try:
                status=load(p/'status.json');assert status['status']=='COMPLETE' and status.get('smoke') is False,'Only COMPLETE FULL Tabular output'
                ds=read_frame(record(p/'select_predictions_tabular.csv'),roles['select'])
                da=read_frame(record(p/'audit_predictions_tabular.csv'),roles['audit'])
                dt=read_frame(record(p/'test_predictions_tabular.csv'),sample.id)
                assert np.array_equal(labels(ds.is_fraud),labels(dev['select'].is_fraud)) and np.array_equal(labels(da.is_fraud),labels(dev['audit'].is_fraud))
                pending=[]
                for col in ds:
                    if col in ['id','is_fraud'] or col not in da or col not in dt:continue
                    pending.append((f'tabular{j}::{col}',validate(ds[col],col),validate(da[col],col),validate(dt[col],col)))
                for values in pending:add(*values)
                event('TABULAR_ADDED',path=str(p),models=len(pending),test_regime='full-data refit/full eligible context pool')
            except (AssertionError,ValueError,FileNotFoundError,KeyError) as error:
                skip.append(dict(source=str(p),reason=str(error)));event('OPTIONAL_BANK_SKIPPED',path=str(p),reason=str(error))
    if cfg.get('include_long',True):
        candidates=sorted({p.parent for q in search for p in q.rglob('heldout_bank.npz') if (p.parent/'final_bank.npz').exists()})
        for j,p in enumerate(candidates):
            try:
                status=load(p/'status.json');assert status['status']=='COMPLETE' and status.get('smoke') is False,'Only COMPLETE FULL LONG output'
                with np.load(record(p/'roles.npz'),allow_pickle=False) as r:
                    assert set(r['train_ids'])==set(tr.id),'LONG train IDs differ'
                    for role in ['select','audit']:
                        source_ids=r['train_ids'][r[role]]
                        assert set(source_ids)==set(roles[role]),'LONG split differs from V4'
                        assert np.array_equal(r['y'][r[role]],labels(train.loc[source_ids,'is_fraud'])),'LONG labels differ'
                with np.load(record(p/'heldout_bank.npz'),allow_pickle=False) as h, np.load(record(p/'final_bank.npz'),allow_pickle=False) as t:
                    def align(ids,wanted,values):
                        assert len(np.unique(ids))==len(ids) and set(ids)==set(wanted),'LONG role/test ID mismatch'
                        return pd.DataFrame(values,index=ids).loc[wanted].to_numpy()
                    s=align(h['select_ids'],roles['select'],h['select']);a=align(h['audit_ids'],roles['audit'],h['audit'])
                    test=align(t['ids'],sample.id,t['score']);nn=t['names'].astype(str).tolist()
                assert s.shape[1]==a.shape[1]==test.shape[1]==len(nn)
                for k,name in enumerate(nn):add(f'long{j}::{name}',expit(s[:,k]),expit(a[:,k]),expit(test[:,k]))
                event('LONG_ADDED',path=str(p),models=len(nn),test_regime='full-data refit')
            except (AssertionError,ValueError,FileNotFoundError,KeyError) as error:
                skip.append(dict(source=str(p),reason=str(error)));event('OPTIONAL_BANK_SKIPPED',path=str(p),reason=str(error))
    arrays=[np.column_stack(v) for v in [S,A,T]];keep=[];duplicates=[]
    for k,name in enumerate(names):
        match=next((i for i in keep if all(np.array_equal(v[:,i],v[:,k]) for v in arrays)),None)
        if match is None:keep.append(k)
        else:duplicates.append(dict(removed=name,same_as=names[match]))
    arrays=[v[:,keep] for v in arrays];names=[names[k] for k in keep];groups=[groups[k] for k in keep]
    dump(out/'input_manifest.json',dict(files=manifest,V4=str(base),names=names,families=groups,skipped=skip,duplicates=duplicates,
        public_prediction_files_loaded=False,network_used=False,role_note='Historical development roles; final test uses the prior pipelines full-data inference regimes'))
    event('OWN_BANK_READY',models=names,rows={k:len(v) for k,v in roles.items()},skipped=skip)
    return dict(train=tr,test=te,sample=sample,roles=roles,train_index=train,feature_groups=raw_groups,
        S=arrays[0],A=arrays[1],T=arrays[2],yS=labels(dev['select'].is_fraud),yA=labels(dev['audit'].is_fraud),names=names,families=groups)
