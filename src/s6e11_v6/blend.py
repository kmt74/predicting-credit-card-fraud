"""Anchor-residual stacking and nonnegative direct-AUC blending with meta CV."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold,GroupKFold
from threadpoolctl import threadpool_limits

from .core import atomic_npz,check_budget,dump,logodds


def ranks(reference,values):
    out=np.empty_like(values)
    for j in range(values.shape[1]):
        r=np.sort(reference[:,j]);lo=np.searchsorted(r,values[:,j],'left');hi=np.searchsorted(r,values[:,j],'right')
        out[:,j]=logodds(np.clip(((lo+hi)/2+.5)/(len(r)+1),1e-5,1-1e-5))
    return out


def features(reference,values,space,spec=None):
    rr=ranks(reference,reference) if space=='rank' else reference
    vv=ranks(reference,values) if space=='rank' else values
    a=rr[:,1:]-rr[:,[0]];b=vv[:,1:]-vv[:,[0]]
    if spec is None:
        spec=dict(mean=a.mean(0).tolist(),scale=np.maximum(a.std(0),.05).tolist(),
                  tail_threshold=float(np.quantile(reference[:,0],.95)))
    b=np.clip((b-np.array(spec['mean']))/np.array(spec['scale']),-8,8)
    return np.column_stack([b,b*(values[:,[0]]>=spec['tail_threshold'])]),spec


def fit_residual(z,y,space,regularization):
    x,spec=features(z,z,space)
    def objective(beta):
        p=z[:,0]+x@beta
        loss=np.mean(np.logaddexp(0,p)-y*p)+regularization*.5*np.dot(beta,beta)
        grad=x.T@(expit(p)-y)/len(y)+regularization*beta
        return float(loss),grad
    with threadpool_limits(2):
        result=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',
                        bounds=[(-2.,2.)]*x.shape[1],options=dict(maxiter=400,ftol=1e-12,gtol=1e-8))
    assert result.success,'Residual meta optimizer failed: '+result.message
    return dict(kind='residual',space=space,regularization=regularization,beta=result.x.tolist(),**spec)


def fit_auc(z,y,space):
    zz=ranks(z,z) if space=='rank' else z
    weights=np.zeros(z.shape[1]);weights[0]=1.;current=zz[:,0].copy();best=roc_auc_score(y,current)
    probes=[(roc_auc_score(y,.75*current+.25*zz[:,j]),j) for j in range(1,z.shape[1])]
    candidates=[j for _,j in sorted(probes,reverse=True)[:6]]
    for _ in range(2):
        choice=None
        for j in candidates:
            for amount in [.01,.025,.05,.1,.2,.35,.5]:
                ww=(1-amount)*weights;ww[j]+=amount
                if ww[0]<.5-1e-8:continue
                p=(1-amount)*current+amount*zz[:,j];auc=roc_auc_score(y,p)
                if auc>best+2e-6:best=float(auc);choice=(ww,p)
        if choice is None:break
        weights,current=choice
    return dict(kind='auc',space=space,weights=weights.tolist(),anchor_minimum=.5)


def apply(reference,values,spec):
    if spec['kind']=='single':return values[:,spec['index']]
    if spec['kind']=='auc':
        z=ranks(reference,values) if spec['space']=='rank' else values
        return z@np.array(spec['weights'])
    x,_=features(reference,values,spec['space'],spec)
    return values[:,0]+x@np.array(spec['beta'])


def paired_ci(y,p,anchor,n,seed):
    rng=np.random.default_rng(seed);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);d=[]
    for _ in range(n):
        ix=np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]
        d.append(roc_auc_score(y[ix],p[ix])-roc_auc_score(y[ix],anchor[ix]))
    return np.quantile(d,[.05,.95]).tolist()


def select(z,y,groups,cfg):
    if len(np.unique(groups))==len(groups):
        folds=list(StratifiedKFold(cfg['meta_folds'],shuffle=True,random_state=cfg['seed']+99).split(z,y))
    else:
        folds=list(GroupKFold(cfg['meta_folds'],shuffle=True,random_state=cfg['seed']+99).split(z,groups=groups))
    recipes=[dict(kind='single',index=j) for j in range(z.shape[1])]
    recipes += [dict(kind='auc',space=s) for s in ['logit','rank']]
    recipes += [dict(kind='residual',space=s,regularization=r) for s in ['logit','rank'] for r in [.0001,.001,.01]]
    records=[];predictions=[]
    for recipe in recipes:
        check_budget();p=np.empty(len(y))
        if recipe['kind']=='single':p=z[:,recipe['index']].copy()
        else:
            for a,b in folds:
                spec=(fit_auc(z[a],y[a],recipe['space']) if recipe['kind']=='auc' else
                      fit_residual(z[a],y[a],recipe['space'],recipe['regularization']))
                p[b]=apply(z[a],z[b],spec)
        deltas=[float(roc_auc_score(y[b],p[b])-roc_auc_score(y[b],z[b,0])) for _,b in folds]
        records.append(dict(recipe=recipe,cv_auc=float(roc_auc_score(y,p)),fold_deltas=deltas))
        predictions.append(p)
    winner=int(np.argmax([r['cv_auc'] for r in records]));rec=records[winner];p=predictions[winner]
    delta=float(roc_auc_score(y,p)-roc_auc_score(y,z[:,0]));ci=paired_ci(y,p,z[:,0],cfg['bootstrap'],cfg['seed'])
    accepted=(delta>=cfg['promotion_delta'] and ci[0]>0 and
              np.mean(np.array(rec['fold_deltas'])>0)>=cfg['min_positive_fraction'])
    recipe=rec['recipe']
    spec=(recipe if recipe['kind']=='single' else fit_auc(z,y,recipe['space']) if recipe['kind']=='auc' else
          fit_residual(z,y,recipe['space'],recipe['regularization']))
    return dict(selected=spec if accepted else dict(kind='single',index=0),challenger=spec,accepted=bool(accepted),
                evidence=dict(delta=delta,ci90=ci,fold_deltas=rec['fold_deltas'],
                              caveat='Conditional after candidate search; reused development split, not external evidence'),
                recipes=records)


def collect(out,baseline):
    out=Path(out);roles=np.load(out/'roles.npz');n=len(roles['select'])
    if (out/'anchors.npz').exists():
        anchor=np.load(out/'anchors.npz');names=['v4_logistic_rank'];ss=[logodds(anchor['select'])];aa=[logodds(anchor['audit'])];tt=[logodds(anchor['test'])]
    else:
        assert json.loads((out/'contract.json').read_text())['config']['smoke']
        f=np.load(out/'glm/fit_predictions.npz');t=np.load(out/'glm/full_predictions.npz')
        names=['glm_smoke_anchor'];ss=[f['score'][:n]];aa=[f['score'][n:]];tt=[t['score']]
    if baseline:
        base=Path(baseline);dev={r:pd.read_csv(base/f'{r}_predictions.csv').set_index('id').loc[
            roles['train_ids'][roles[r]]] for r in ['select','audit']}
        for col in dev['select']:
            if not col.startswith('a0.5|single::'):continue
            name=col.split('::')[1];path=base/f'submission_{name}.csv'
            if not path.exists():continue
            d=pd.read_csv(path).set_index('id').loc[roles['test_ids'],'is_fraud'].to_numpy()
            names.append(name);ss.append(logodds(dev['select'][col].to_numpy()));aa.append(logodds(dev['audit'][col].to_numpy()));tt.append(logodds(d))
    cfg=json.loads((out/'contract.json').read_text())['config']
    for name in ['glm']+[f'glm_s{s}' for s in cfg['smoothing']]+['lightgbm','xgboost','catboost','ebm','tabm','cnn']:
        path=out/name/'fit_predictions.npz'
        if not path.exists():
            cfg=json.loads((out/'contract.json').read_text())['config']
            if name in ['tabm','cnn'] and not cfg['include_neural']:continue
            assert json.loads((out/name/'status.json').read_text())['status']=='SKIPPED',name
            continue
        f=np.load(path);t=np.load(out/name/'full_predictions.npz')
        assert np.array_equal(f['ids'],np.r_[roles['select'],roles['audit']]) and np.array_equal(t['ids'],roles['test'])
        names.append('v6_'+name);ss.append(f['score'][:n]);aa.append(f['score'][n:]);tt.append(t['score'])
    arrays=[np.column_stack(a) for a in [ss,aa,tt]]
    assert all(np.isfinite(a).all() for a in arrays)
    return names,*arrays


def run(out,baseline,cfg):
    out=Path(out);roles=np.load(out/'roles.npz');names,S,A,T=collect(out,baseline)
    y=roles['y'][roles['select']]
    frozen=select(S,y,roles['groups'][roles['select']],cfg);frozen['names']=names
    # Freeze weights before reading audit labels or audit metrics.
    path=out/'frozen_selection.json'
    if path.exists():assert json.loads(path.read_text())==frozen,'Frozen policy changed on resume'
    else:dump(path,frozen)
    selected=apply(S,A,frozen['selected']);challenger=apply(S,A,frozen['challenger'])
    ya=roles['y'][roles['audit']]
    report=dict(accepted=frozen['accepted'],selection_evidence=frozen['evidence'],
                audit_auc=float(roc_auc_score(ya,selected)),anchor_auc=float(roc_auc_score(ya,A[:,0])),
                challenger_audit_auc=float(roc_auc_score(ya,challenger)),
                audit_ci90=paired_ci(ya,selected,A[:,0],cfg['bootstrap'],cfg['seed']+1),
                public_auc=None,limitation='Reused V3/V4/V5 AUDIT; not a fresh external test')
    dump(out/'audit_report.json',report)
    atomic_npz(out/'prediction_bank.npz',select=S,audit=A,test=T,names=np.array(names))
    pd.DataFrame(S,columns=names).corr(method='spearman').to_csv(out/'select_correlations.csv')
    metrics=[]
    for j,name in enumerate(names):metrics.append(dict(model=name,select_auc=float(roc_auc_score(y,S[:,j]))))
    pd.DataFrame(metrics).to_csv(out/'component_select_metrics.csv',index=False)
    sample=pd.read_csv(out/'sample_submission.csv');assert np.array_equal(sample.id,roles['test_ids'])
    exports={'submission.csv':apply(S,T,frozen['selected']),
             'submission_challenger.csv':apply(S,T,frozen['challenger']),'submission_anchor.csv':T[:,0]}
    exports.update({'submission_'+name+'.csv':T[:,j] for j,name in enumerate(names) if name.startswith('v6_')})
    for name,score in exports.items():
        p=expit(score);assert np.isfinite(p).all() and len(p)==len(sample)
        d=sample.copy();d['is_fraud']=p;d.to_csv(out/name,index=False,float_format='%.10f')
    return report
