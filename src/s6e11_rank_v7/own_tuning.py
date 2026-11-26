"""Optional postprocessor tuning on the team's held-out predictions, never public scores."""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold,GroupKFold
from .inputs import dump,sha
from .recipes import percentile,rank_logit,zone_bottom
from .zones import masks


def grid(deep=True):
    alphas=[-.2,-.1,0.,.05,.1,.2,.35,.5] if deep else [0.,.1,.2]
    quantiles=[.90,.95,.99] if deep else [.95]
    tails=[1.5,3.,6.] if deep else [3.]
    result=[dict(alpha=0.,quantile=.95,tail=3.,zone=False)]
    for a,q,t,z in product(alphas,quantiles,tails,[False,True]):
        p=dict(alpha=a,quantile=q,tail=t,zone=z)
        if p not in result:result.append(p)
    return result


def fit_cap(base,other,p):return float(np.quantile(abs(rank_logit(other)-rank_logit(base)),p['quantile']))


def apply(base,other,zone,p,cap):
    a,b=rank_logit(base),rank_logit(other)
    score=a+(p['alpha']/(1+abs(a)/p['tail']))*np.clip(b-a,-cap,cap)
    return zone_bottom(score,zone) if p['zone'] else percentile(score)


def best(base,other,y,z,options):
    record=None
    for p in options:
        cap=fit_cap(base,other,p);pred=apply(base,other,z,p,cap);auc=float(roc_auc_score(y,pred))
        if record is None or auc>record['auc']+1e-12:record=dict(params=p,cap=cap,auc=auc)
    return record


def tune(cfg,competition_dir):
    """Three already-produced prediction banks must have common column semantics."""
    folder=Path(cfg['out'])/'own_tuning';folder.mkdir(parents=True,exist_ok=True)
    paths={k:Path(cfg[k+'_file']) for k in ['select','audit','test']}
    columns=[cfg['base_column'],cfg['alternative_column']];assert len(set(columns))==2
    banks={k:pd.read_csv(p) for k,p in paths.items()}
    raw_train=pd.read_csv(Path(competition_dir)/'train.csv');raw_test=pd.read_csv(Path(competition_dir)/'test.csv')
    sample=pd.read_csv(Path(competition_dir)/'sample_submission.csv');train=raw_train.set_index('id',verify_integrity=True)
    assert set(banks['select'].id).isdisjoint(banks['audit'].id),'SELECT and AUDIT overlap'
    prepared={}
    for role,d in banks.items():
        assert d.id.is_unique and set(columns)<=set(d)
        if role=='test':
            assert set(d.id)==set(sample.id);d=d.set_index('id').loc[sample.id].reset_index()
            features=raw_test.set_index('id').loc[d.id]
        else:
            assert d.id.isin(train.index).all() and 'is_fraud' in d
            features=train.loc[d.id];assert np.array_equal(pd.to_numeric(d.is_fraud).to_numpy(),features.is_fraud.to_numpy())
        values=d[columns].to_numpy(dtype=float);assert np.isfinite(values).all()
        prepared[role]=dict(data=d,values=values,zone=masks(features)['union'])
    s=prepared['select'];a,b=s['values'].T;y=s['data'].is_fraud.to_numpy(dtype=int);z=s['zone']
    features=train.loc[s['data'].id].drop(columns='is_fraud')
    groups=pd.util.hash_pandas_object(features,index=False).to_numpy()
    audit_groups=pd.util.hash_pandas_object(train.loc[banks['audit'].id].drop(columns='is_fraud'),index=False).to_numpy()
    assert not np.intersect1d(groups,audit_groups).size,'Duplicate feature groups cross SELECT/AUDIT'
    n=cfg.get('outer_folds',5)
    if len(np.unique(groups))==len(groups):folds=list(StratifiedKFold(n,shuffle=True,random_state=2026).split(a,y))
    else:folds=list(GroupKFold(n).split(a,y,groups))
    options=grid(cfg.get('deep',True));nested=[];oof=np.empty(len(y))
    for k,(it,iv) in enumerate(folds):
        record=best(a[it],b[it],y[it],z[it],options);p=apply(a[iv],b[iv],z[iv],record['params'],record['cap'])
        auc=float(roc_auc_score(y[iv],p));base_auc=float(roc_auc_score(y[iv],a[iv]));oof[iv]=p
        nested.append(dict(fold=k,train_rows=len(it),valid_rows=len(iv),auc=auc,baseline_auc=base_auc,delta=auc-base_auc,choice=record))
        print('OWN NESTED',nested[-1],flush=True)
    deltas=np.array([r['delta'] for r in nested]);winner=best(a,b,y,z,options)
    accepted=bool(deltas.mean()>=cfg.get('minimum_delta',.0001) and (deltas>0).sum()>=max(1,n-1))
    frozen=dict(candidate=winner,accepted=accepted,selected=winner if accepted else dict(params=options[0],cap=fit_cap(a,b,options[0])),
        nested_folds=nested,mean_delta=float(deltas.mean()),positive_folds=int((deltas>0).sum()),
        scope='Team SELECT-only postprocessor selection; AUDIT excluded from choice. Producer leakage and adaptive public zone thresholds are not made independent by this wrapper.',
        columns=columns,input_hashes={k:sha(p) for k,p in paths.items()},public_scores_used=False)
    dump(folder/'frozen.json',frozen)  # Freeze before computing audit metrics.
    selected=frozen['selected'];hold=prepared['audit'];ha,hb=hold['values'].T
    pred=apply(ha,hb,hold['zone'],selected['params'],selected['cap'])
    dump(folder/'audit_report.json',dict(baseline_auc=float(roc_auc_score(hold['data'].is_fraud,ha)),
        selected_auc=float(roc_auc_score(hold['data'].is_fraud,pred)),selected_from='SELECT only',public_auc=None))
    te=prepared['test'];ta,tb=te['values'].T;test=apply(ta,tb,te['zone'],selected['params'],selected['cap'])
    from .run import export
    export(folder/'submission_own_tuned.csv',sample.id.to_numpy(),test)
    pd.DataFrame(dict(id=s['data'].id,is_fraud=y,conditional_nested_score=oof)).to_csv(folder/'select_nested_predictions.csv',index=False)
    return frozen
