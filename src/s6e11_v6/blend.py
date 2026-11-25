"""Anchor-residual stacking and nonnegative direct-AUC blending with meta CV."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.linear_model import LogisticRegression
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
    if z.shape[1]==1:return dict(kind='single',index=0)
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
    if spec['kind']=='mean':
        if spec['space']=='prob':return logodds(expit(values).mean(1))
        if spec['space']=='rankprob':return logodds(expit(ranks(reference,values)).mean(1))
        return values.mean(1)
    if spec['kind']=='stack':
        z=ranks(reference,values) if spec['space']=='rank' else values
        return ((z-np.array(spec['mean']))/np.array(spec['scale']))@np.array(spec['coef'])+spec['intercept']
    if spec['kind']=='auc':
        z=ranks(reference,values) if spec['space']=='rank' else values
        return z@np.array(spec['weights'])
    x,_=features(reference,values,spec['space'],spec)
    return values[:,0]+x@np.array(spec['beta'])


def meta_folds(y,groups,n,seed):
    if len(np.unique(groups))==len(groups):return list(StratifiedKFold(n,shuffle=True,random_state=seed).split(y,y))
    return list(GroupKFold(n,shuffle=True,random_state=seed).split(y,groups=groups))


def fit_greedy(z,y):
    anchor=z[:,0];weights=np.zeros(z.shape[1]);counts=np.zeros(z.shape[1]);best=float(roc_auc_score(y,anchor))
    for step in range(12):
        choices=[]
        for j in range(z.shape[1]):
            c=counts.copy();c[j]+=1;w=.5*c/c.sum();w[0]+=.5
            choices.append((float(roc_auc_score(y,np.sum(z*w,axis=1))),j,w))
        score,j,w=max(choices,key=lambda r:r[0])
        if score<=best+2e-6:break
        counts[j]+=1;weights=w;best=score
    if not counts.sum():weights[0]=1.
    return dict(kind='auc',space='logit',weights=weights.tolist(),anchor_minimum=.5)


def fit_base(z,y,recipe,cfg):
    if z.shape[1]==1:return dict(kind='single',index=0)
    ix=np.arange(len(y))
    if len(ix)>cfg['meta_optimization_rows']:
        from sklearn.model_selection import train_test_split
        ix,_=train_test_split(ix,train_size=cfg['meta_optimization_rows'],stratify=y,random_state=cfg['seed'])
    zz,yy=z[ix],y[ix];kind=recipe['kind']
    if kind=='best_single':spec=dict(kind='single',index=int(np.argmax([roc_auc_score(yy,zz[:,j]) for j in range(zz.shape[1])])))
    elif kind=='mean':spec=recipe.copy()
    elif kind=='auc':spec=fit_auc(zz,yy,recipe['space'])
    elif kind=='greedy':spec=fit_greedy(zz,yy)
    elif kind=='residual':spec=fit_residual(zz,yy,recipe['space'],recipe['regularization'])
    elif kind=='stack':
        x=ranks(zz,zz) if recipe['space']=='rank' else zz
        mean=x.mean(0);scale=np.maximum(x.std(0),.05)
        with threadpool_limits(2):
            model=LogisticRegression(C=recipe['C'],max_iter=600,tol=1e-7).fit((x-mean)/scale,yy)
        spec=dict(kind='stack',space=recipe['space'],coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),
                  mean=mean.tolist(),scale=scale.tolist())
    else:spec=recipe.copy()
    spec['reference_indices']=ix.tolist() if len(ix)<len(y) else None
    return spec


def apply_policy(reference,values,spec):
    if spec.get('reference_indices') is not None:reference=reference[np.array(spec['reference_indices'])]
    p=apply(reference,values,spec)
    if spec.get('calibration') is not None:
        a,b=spec['calibration'];p=a*p+b
    return p


def choose_recipe(z,y,groups,cfg,seed):
    if z.shape[1]==1:
        recipe=dict(kind='single',index=0)
        return recipe,z[:,0].copy(),[dict(recipe=recipe,mean_inner_auc=float(roc_auc_score(y,z[:,0])),fold_auc=[])]
    menu=[dict(kind='single',index=0),dict(kind='best_single')]
    menu += [dict(kind='mean',space=s) for s in ['prob','logit','rankprob']]
    menu += [dict(kind='auc',space=s) for s in ['logit','rank']]+[dict(kind='greedy')]
    menu += [dict(kind='stack',space='logit',C=c) for c in [.01,.1]]
    menu += [dict(kind='residual',space='logit',regularization=r) for r in [.001,.01]]
    folds=meta_folds(y,groups,cfg['meta_inner_folds'],seed);records=[];predictions=[]
    for recipe in menu:
        check_budget();p=np.empty(len(y));scores=[]
        for a,b in folds:
            spec=fit_base(z[a],y[a],recipe,cfg);p[b]=apply_policy(z[a],z[b],spec)
            scores.append(float(roc_auc_score(y[b],p[b])))
        records.append(dict(recipe=recipe,mean_inner_auc=float(np.mean(scores)),fold_auc=scores));predictions.append(p)
    winner=int(np.argmax([r['mean_inner_auc'] for r in records]))
    return records[winner]['recipe'],predictions[winner],records


def fit_policy(z,y,recipe,oof,cfg):
    spec=fit_base(z,y,recipe,cfg)
    if spec['kind']=='single' and spec['index']==0:return spec
    # Crossfit recipe scores (not in-sample fitted scores) train this monotone calibration.
    def objective(beta):
        p=beta[0]*oof+beta[1];loss=np.mean(np.logaddexp(0,p)-y*p)+1e-5*beta[0]**2
        e=expit(p)-y
        return float(loss),np.array([np.mean(e*oof)+2e-5*beta[0],np.mean(e)])
    result=minimize(objective,np.array([1.,0.]),jac=True,method='L-BFGS-B',bounds=[(.05,20.),(-30.,30.)])
    assert result.success,result.message
    spec['calibration']=result.x.tolist();return spec


def select(z,y,groups,cfg):
    outer=meta_folds(y,groups,cfg['meta_folds'],cfg['seed']+99);oof=np.empty(len(y));outer_records=[]
    for k,(a,b) in enumerate(outer):
        check_budget();recipe,inner_oof,search=choose_recipe(z[a],y[a],groups[a],cfg,cfg['seed']+k)
        spec=fit_policy(z[a],y[a],recipe,inner_oof,cfg);oof[b]=apply_policy(z[a],z[b],spec)
        outer_records.append(dict(fold=k,recipe=recipe,inner_selection=search,
            auc=float(roc_auc_score(y[b],oof[b])),delta=float(roc_auc_score(y[b],oof[b])-roc_auc_score(y[b],z[b,0])),
            valid_rows=len(b),positive_valid=int(y[b].sum())))
    delta=float(roc_auc_score(y,oof)-roc_auc_score(y,z[:,0]));fold_deltas=[r['delta'] for r in outer_records]
    ci=paired_ci(y,oof,z[:,0],cfg['bootstrap'],cfg['seed'],groups)
    ci95=paired_ci(y,oof,z[:,0],cfg['bootstrap'],cfg['seed'],groups,levels=(.025,.975))
    accepted=delta>=cfg['promotion_delta'] and ci[0]>0 and np.mean(np.array(fold_deltas)>0)>=cfg['min_positive_fraction']
    recipe,inner_oof,records=choose_recipe(z,y,groups,cfg,cfg['seed']+777)
    spec=fit_policy(z,y,recipe,inner_oof,cfg)
    return dict(selected=spec if accepted else dict(kind='single',index=0),challenger=spec,accepted=bool(accepted),
        evidence=dict(delta=delta,ci90=ci,ci95=ci95,fold_deltas=fold_deltas,
                      caveat='Nested family/weight selection and crossfit calibration; dataset/audit reused, not external evidence'),
        recipes=records,outer_folds=outer_records,
        protocol='Outer meta validation excludes family/C/weight/rank-CDF/scaler/calibration selection')


def paired_ci(y,p,anchor,n,seed,groups=None,levels=(.05,.95)):
    rng=np.random.default_rng(seed);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);d=[]
    unique,inverse=np.unique(groups,return_inverse=True) if groups is not None else (np.arange(len(y)),np.arange(len(y)))
    for _ in range(n):
        if len(unique)==len(y):
            ix=np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]
            d.append(roc_auc_score(y[ix],p[ix])-roc_auc_score(y[ix],anchor[ix]))
        else:
            w=np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique))[inverse]
            if np.sum(w[y==1])==0 or np.sum(w[y==0])==0:continue
            d.append(roc_auc_score(y,p,sample_weight=w)-roc_auc_score(y,anchor,sample_weight=w))
    return np.quantile(d,levels).tolist()


def select_legacy(z,y,groups,cfg):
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
    paths=[out/'glm/fit_predictions.npz']+sorted(out.glob('candidates/*/fit_predictions.npz'))
    for path in paths:
        name=path.parent.name
        f=np.load(path);t=np.load(path.parent/'full_predictions.npz')
        assert np.array_equal(f['ids'],np.r_[roles['select'],roles['audit']]) and np.array_equal(t['ids'],roles['test'])
        names.append('v6_'+name);ss.append(f['score'][:n]);aa.append(f['score'][n:]);tt.append(t['score'])
    arrays=[np.column_stack(a) for a in [ss,aa,tt]]
    assert all(np.isfinite(a).all() for a in arrays)
    keep=[];duplicates=[]
    for j,name in enumerate(names):
        match=next((k for k in keep if all(np.array_equal(a[:,j],a[:,k]) for a in arrays)),None)
        if match is None:keep.append(j)
        else:duplicates.append(dict(removed=name,same_as=names[match]))
    dump(out/'bank_deduplication.json',dict(duplicates=duplicates,policy='Exact predictions only; low correlation is not a retention criterion'))
    return [names[j] for j in keep],*[a[:,keep] for a in arrays]


def run(out,baseline,cfg):
    out=Path(out);roles=np.load(out/'roles.npz');names,S,A,T=collect(out,baseline)
    y=roles['y'][roles['select']]
    frozen=select(S,y,roles['groups'][roles['select']],cfg);frozen['names']=names
    # Freeze weights before reading audit labels or audit metrics.
    path=out/'frozen_selection.json'
    if path.exists():assert json.loads(path.read_text())==frozen,'Frozen policy changed on resume'
    else:dump(path,frozen)
    selected=apply_policy(S,A,frozen['selected']);challenger=apply_policy(S,A,frozen['challenger'])
    ya=roles['y'][roles['audit']]
    report=dict(accepted=frozen['accepted'],selection_evidence=frozen['evidence'],
                audit_auc=float(roc_auc_score(ya,selected)),anchor_auc=float(roc_auc_score(ya,A[:,0])),
                challenger_audit_auc=float(roc_auc_score(ya,challenger)),
                audit_ci90=paired_ci(ya,selected,A[:,0],cfg['bootstrap'],cfg['seed']+1,roles['groups'][roles['audit']]),
                public_auc=None,limitation='Reused V3/V4/V5 AUDIT; not a fresh external test')
    dump(out/'audit_report.json',report)
    atomic_npz(out/'prediction_bank.npz',select=S,audit=A,test=T,names=np.array(names))
    pd.DataFrame(S,columns=names).corr(method='spearman').to_csv(out/'select_correlations.csv')
    metrics=[];marginal=[]
    from sklearn.metrics import average_precision_score
    for j,name in enumerate(names):
        metrics.append(dict(model=name,select_auc=float(roc_auc_score(y,S[:,j])),select_ap=float(average_precision_score(y,S[:,j]))))
        for w in [.1,.25,.5]:
            marginal.append(dict(model=name,weight=w,delta=float(roc_auc_score(y,(1-w)*S[:,0]+w*S[:,j])-roc_auc_score(y,S[:,0]))))
    pd.DataFrame(metrics).to_csv(out/'component_select_metrics.csv',index=False)
    pd.DataFrame(marginal).to_csv(out/'marginal_gain_diagnostics.csv',index=False)
    dump(out/'diversity_interpretation.json',dict(marginal='Fixed-weight development probes only; not nested validation or selection gate',
         policy='Nested outer meta scores in frozen_selection.json decide promotion; correlation alone never does'))
    sample=pd.read_csv(out/'sample_submission.csv');assert np.array_equal(sample.id,roles['test_ids'])
    exports={'submission.csv':apply_policy(S,T,frozen['selected']),
             'submission_challenger.csv':apply_policy(S,T,frozen['challenger']),'submission_anchor.csv':T[:,0]}
    exports.update({'submission_'+name+'.csv':T[:,j] for j,name in enumerate(names) if name.startswith('v6_')})
    for name,score in exports.items():
        p=expit(score);assert np.isfinite(p).all() and len(p)==len(sample)
        d=sample.copy();d['is_fraud']=p;d.to_csv(out/name,index=False,float_format='%.10f')
    return report
