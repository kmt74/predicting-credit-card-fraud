"""Small-library ensemble selection with outer pipeline/wrapper validation."""
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from s6e11_v6.core import check_budget,dump,atomic_npz,logodds
from s6e11_v6.blend import ranks,fit_residual,apply as old_apply,meta_folds,paired_ci


def platt(p,y):
    def objective(b):
        z=b[0]*p+b[1];e=expit(z)-y
        return np.mean(np.logaddexp(0,z)-y*z)+1e-5*b[0]**2,np.array([np.mean(e*p)+2e-5*b[0],np.mean(e)])
    fit=minimize(objective,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(.02,30.),(-40.,40.)])
    if not fit.success:raise RuntimeError('Calibration optimizer failed: '+str(fit.message))
    return fit.x


def row_subset(y,n,seed):
    if len(y)<=n:return np.arange(len(y))
    return train_test_split(np.arange(len(y)),train_size=n,stratify=y,random_state=seed)[0]


def auc_weights(z,y,floor=0.):
    w=np.zeros(z.shape[1]);w[0]=1.;current=z[:,0];best=roc_auc_score(y,current)
    for _ in range(3):
        choice=None
        for j in range(z.shape[1]):
            for amount in [.025,.05,.1,.25,.5,1.]:
                ww=(1-amount)*w;ww[j]+=amount
                if ww[0]<floor-1e-10:continue
                p=z@ww;v=roc_auc_score(y,p)
                if v>best+1e-6:best=float(v);choice=(ww,p)
        if choice is None:break
        w,current=choice
    return w


def greedy_weights(z,y,cfg,floor,groups=None):
    weights=[]
    for bag in range(cfg['ces_bags']):
        ix=row_subset(y,min(cfg['ces_rows'],max(40,int(len(y)*.8))),cfg['seed']+bag)
        if groups is not None and len(np.unique(groups))<len(groups):
            unique,inverse=np.unique(groups,return_inverse=True);rng=np.random.default_rng(cfg['seed']+bag)
            count=max(1,min(len(unique),int(len(unique)*min(.8,cfg['ces_rows']/len(y)))))
            chosen=rng.choice(len(unique),count,replace=False);ix=np.flatnonzero(np.isin(inverse,chosen))
            if len(np.unique(y[ix]))<2:ix=np.arange(len(y))
        a,b=z[ix],y[ix];counts=np.zeros(z.shape[1]);w=np.zeros(z.shape[1]);w[0]=1.;best=roc_auc_score(b,a[:,0])
        for _ in range(cfg['ces_steps']):
            candidates=[]
            for j in range(z.shape[1]):
                c=counts.copy();c[j]+=1;v=(1-floor)*c/c.sum();v[0]+=floor
                candidates.append((roc_auc_score(b,a@v),j,v))
            score,j,v=max(candidates,key=lambda c:c[0])
            if score<=best+1e-6:break
            counts[j]+=1;w=v;best=score
        weights.append(w)
    return np.mean(weights,axis=0)


def pair_objective(w,d,tau,ridge,center):
    value=0.;grad=np.zeros(len(w))
    for start in range(0,len(d),65536):
        x=d[start:start+65536];margin=(x@w)/tau
        value+=np.logaddexp(0,-margin).sum();grad-=(x.T@expit(-margin))/tau
    value=value/len(d)+ridge*.5*np.sum((w-center)**2)
    grad=grad/len(d)+ridge*(w-center)
    return float(value),grad


def pair_weights(z,y,cfg,tau,ridge,floor,final=False):
    rng=np.random.default_rng(cfg['seed']);n=cfg['pair_final'] if final else cfg['pair_search']
    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    # At most 2M x library size, never all positive-negative pairs.
    d=z[rng.choice(pos,n)]-z[rng.choice(neg,n)];center=np.zeros(z.shape[1]);center[0]=1.
    result=minimize(lambda w:pair_objective(w,d,tau,ridge,center),center,jac=True,method='SLSQP',
        bounds=[(floor,1.)]+[(0.,1.)]*(z.shape[1]-1),constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(len(w)))],
        options=dict(maxiter=120,ftol=1e-9))
    if not result.success:raise RuntimeError('Pairwise simplex optimization failed: '+str(result.message))
    w=np.maximum(result.x,0);return w/w.sum()


def menu(wrapper=False,smoke=False):
    options=[dict(kind='single',index=0),dict(kind='best_single')]
    options.extend(dict(kind='mean',space=s) for s in ['prob','logit','rankprob'])
    floors=[0.,.25,.5,.75] if wrapper and not smoke else [0.]
    for floor in floors:
        options.append(dict(kind='auc',floor=floor))
        options.append(dict(kind='greedy',floor=floor))
    options.extend(dict(kind='stack',C=c) for c in ([.1] if smoke else [.001,.01,.1,1.]))
    options.extend(dict(kind='residual',regularization=r) for r in ([.01] if smoke else [.001,.01,.1]))
    for t in ([1.] if smoke else [.5,1.,2.]):
        options.append(dict(kind='pair',tau=t,ridge=.01,floor=0.))
    return options


def fit_recipe(z,y,recipe,cfg,final=False,calibrate=True,groups=None):
    if z.shape[1]==1:return dict(kind='single',index=0,calibration=None)
    ix=row_subset(y,cfg['meta_rows'],cfg['seed']);a=z[ix].astype('float64');b=y[ix]
    # Supplied z are base crossfit scores (pipeline) or held-out FIT predictions (wrapper).
    cal=np.array([platt(a[:,j],b) for j in range(a.shape[1])]) if calibrate else None
    x=a*cal[:,0]+cal[:,1] if cal is not None else a
    spec=dict(recipe,calibration=cal,reference=x)
    kind=recipe['kind']
    if kind=='single':return dict(recipe,calibration=None)
    if kind=='best_single':
        j=int(np.argmax([roc_auc_score(b,a[:,j]) for j in range(a.shape[1])]))
        return dict(kind='single',index=j,calibration=None,output_cal=None if j==0 else platt(a[:,j],b))
    if kind=='mean':return spec
    with threadpool_limits(cfg['threads']):
        if kind=='auc':spec['weights']=auc_weights(x,b,recipe['floor'])
        elif kind=='greedy':spec['weights']=greedy_weights(x,b,cfg,recipe['floor'],None if groups is None else groups[ix])
        elif kind=='pair':
            scale=np.maximum(x.std(0),.1);spec['pair_scale']=scale
            spec['weights']=pair_weights(x/scale,b,cfg,recipe['tau'],recipe['ridge'],recipe['floor'],final)
        elif kind=='residual':spec['model']=fit_residual(x,b,'logit',recipe['regularization'])
        else:
            mean=x.mean(0);scale=np.maximum(x.std(0),.1)
            model=LogisticRegression(C=recipe['C'],max_iter=1000,tol=1e-7).fit((x-mean)/scale,b)
            if model.n_iter_.max()>=1000:raise RuntimeError('Meta logistic failed to converge')
            spec.update(mean=mean,scale=scale,model=model)
    return spec


def predict(spec,z):
    if spec['kind']=='single':
        score=z[:,spec['index']];cal=spec.get('output_cal')
        return score if cal is None else cal[0]*score+cal[1]
    cal=spec['calibration'];x=z*cal[:,0]+cal[:,1] if cal is not None else z
    kind=spec['kind']
    if kind=='mean':
        if spec['space']=='prob':return logodds(expit(x).mean(1))
        if spec['space']=='rankprob':return logodds(expit(ranks(spec['reference'],x)).mean(1))
        return x.mean(1)
    if kind in ['auc','greedy']:return x@spec['weights']
    if kind=='pair':return (x/spec['pair_scale'])@spec['weights']
    if kind=='residual':return old_apply(spec['reference'],x,spec['model'])
    return spec['model'].decision_function((x-spec['mean'])/spec['scale'])


def choose(z,y,groups,cfg,folder,wrapper=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);result=folder/'choice.json'
    if result.exists():
        r=json.loads(result.read_text());return r['recipe']
    folds=meta_folds(y,groups,cfg['meta_inner_folds'],cfg['seed']+73);records=[]
    for recipe in menu(wrapper,cfg['smoke']):
        check_budget();p=np.full(len(y),np.nan);scores=[]
        try:
            for a,b in folds:
                model=fit_recipe(z[a],y[a],recipe,cfg,groups=groups[a]);p[b]=predict(model,z[b]);scores.append(float(roc_auc_score(y[b],p[b])))
            rec=dict(recipe=recipe,mean_auc=float(np.mean(scores)),fold_auc=scores,status='COMPLETE')
        except (ValueError,RuntimeError) as e:rec=dict(recipe=recipe,status='FAILED',error=repr(e),mean_auc=-1.)
        records.append(rec);dump(folder/'search.json',records)
    best=max(records,key=lambda r:r['mean_auc']);assert best['status']=='COMPLETE'
    dump(result,dict(recipe=best['recipe'],inner_selection_auc=best['mean_auc'],
        scope='Selection only. Outer pipeline or outer wrapper validates whole procedure.'))
    return best['recipe']


def wrapper(S,A,y,ya,groups,cfg,out):
    out=Path(out);folder=out/'wrapper';folder.mkdir(exist_ok=True)
    # No audit labels used until the complete policy is frozen.
    if (folder/'frozen.json').exists():
        if not (out/'audit_report.json').exists():
            selected=joblib.load(folder/'selected.joblib');challenger=joblib.load(folder/'challenger.joblib')
            dump(out/'audit_report.json',dict(main_auc=float(roc_auc_score(ya,predict(selected,A))),anchor_auc=float(roc_auc_score(ya,A[:,0])),
                challenger_auc=float(roc_auc_score(ya,predict(challenger,A))),public_auc=None,reused_audit=True))
        return json.loads((folder/'frozen.json').read_text())
    p=np.full(len(y),np.nan);parts=[]
    for k,(a,b) in enumerate(meta_folds(y,groups,cfg['meta_folds'],cfg['seed']+99)):
        path=folder/f'outer_{k}.npz'
        if path.exists():
            with np.load(path) as d:assert np.array_equal(d['ix'],b);p[b]=d['score']
        else:
            recipe=choose(S[a],y[a],groups[a],cfg,folder/f'outer_{k}',True)
            model=fit_recipe(S[a],y[a],recipe,cfg,groups=groups[a]);p[b]=predict(model,S[b]);atomic_npz(path,ix=b,score=p[b])
        parts.append(float(roc_auc_score(y[b],p[b])-roc_auc_score(y[b],S[b,0])))
    delta=float(roc_auc_score(y,p)-roc_auc_score(y,S[:,0]));ci90=paired_ci(y,p,S[:,0],cfg['bootstrap'],cfg['seed'],groups)
    ci95=paired_ci(y,p,S[:,0],cfg['bootstrap'],cfg['seed'],groups,levels=(.025,.975))
    accepted=bool(delta>=cfg['promotion_delta'] and ci90[0]>0 and np.mean(np.array(parts)>0)>=cfg['min_positive_fraction'])
    recipe=choose(S,y,groups,cfg,folder/'final',True);challenger=fit_recipe(S,y,recipe,cfg,True,groups=groups)
    selected=challenger if accepted else dict(kind='single',index=0,calibration=None)
    joblib.dump(challenger,folder/'challenger.joblib');joblib.dump(selected,folder/'selected.joblib')
    frozen=dict(accepted=accepted,recipe=recipe,delta=delta,ci90=ci90,ci95=ci95,fold_deltas=parts,
        public_auc=None,audit_reused=True,anchor_floor_options=[0,.25,.5,.75],
        caveat='Historical adaptive development; outer wrapper excludes its validation labels from family/weights/calibration selection')
    dump(folder/'frozen.json',frozen)
    report=dict(main_auc=float(roc_auc_score(ya,predict(selected,A))),anchor_auc=float(roc_auc_score(ya,A[:,0])),
        challenger_auc=float(roc_auc_score(ya,predict(challenger,A))),public_auc=None,reused_audit=True)
    dump(out/'audit_report.json',report);return frozen
