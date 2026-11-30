"""New-bank meta CV, inference policy selection and own rank continuation, then freeze."""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from scipy.special import expit,logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from .core import dump,load,check,splits
from .trace import event
from .features import FLAGS


def unit(x):return (rankdata(x,method='average')-.5)/len(x)


def sample(y,maximum,seed):
    if len(y)<=maximum:return np.arange(len(y)),np.ones(len(y))
    rng=np.random.default_rng(seed);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    keep=min(len(neg),max(1,maximum-len(pos)));picked=rng.choice(neg,keep,replace=False)
    ix=np.r_[pos,picked];return ix,np.r_[np.ones(len(pos)),np.full(keep,len(neg)/keep)]


class RankMap:
    def fit(self,P):self.columns=[np.sort(P[:,j]) for j in range(P.shape[1])];return self
    def transform(self,P):
        result=[]
        for j,col in enumerate(self.columns):
            lower=np.searchsorted(col,P[:,j],'left');upper=np.searchsorted(col,P[:,j],'right')
            p=(.5*(lower+upper)+.5)/(len(col)+1);result.append(logit(np.clip(p,1e-6,1-1e-6)))
        return np.column_stack(result)


def greedy_weights(Z,y,cfg,seed):
    rng=np.random.default_rng(seed);weights=[]
    for bag in range(cfg['greedy_bags']):
        check(cfg);ix=np.arange(len(y))
        if bag:
            pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
            ix=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
        z=Z[ix];yy=y[ix];current=np.zeros(len(ix));w=np.zeros(Z.shape[1]);best=-1.;best_w=None
        for step in range(cfg['greedy_steps']):
            values=[roc_auc_score(yy,current+z[:,j]) for j in range(z.shape[1])];j=int(np.argmax(values));w[j]+=1;current+=z[:,j]
            if values[j]>best:best=float(values[j]);best_w=w.copy()
        weights.append(best_w/best_w.sum())
    return np.mean(weights,axis=0),weights


def meta_fit(P,y,families,recipe,cfg):
    if recipe.get('exclude_family'):
        keep=np.flatnonzero(np.asarray(families)!=recipe['exclude_family']);assert len(keep)
        inner=dict(recipe);inner.pop('exclude_family')
        return dict(recipe=recipe,families=list(families),keep=keep,inner=meta_fit(P[:,keep],y,np.asarray(families)[keep],inner,cfg))
    name=recipe['name'];result=dict(recipe=recipe,families=list(families))
    if name=='single':return result
    mapper=RankMap().fit(P);Z=mapper.transform(P);result['mapper']=mapper
    if name=='ridge':
        scaler=StandardScaler().fit(Z);ix,w=sample(y,cfg['meta_rows'],cfg['seed'])
        model=LogisticRegression(C=recipe['C'],solver='lbfgs',max_iter=2000,tol=1e-7)
        model.fit(scaler.transform(Z[ix]),y[ix],sample_weight=w);result.update(model=model,scaler=scaler)
    elif name=='bagged_greedy':
        ix,_=sample(y,cfg['meta_rows'],cfg['seed'])
        result['weights'],bags=greedy_weights(Z[ix],y[ix],cfg,cfg['seed']+19)
        result['bag_weights']=[w.tolist() for w in bags]
    elif name=='greedy':
        ix,_=sample(y,cfg['meta_rows'],cfg['seed']);z=Z[ix];yy=y[ix];current=np.zeros(len(ix));weights=np.zeros(P.shape[1])
        best=-1.;best_weights=None
        for step in range(cfg['greedy_steps']):
            scores=[roc_auc_score(yy,current+z[:,j]) for j in range(z.shape[1])];j=int(np.argmax(scores));weights[j]+=1;current+=z[:,j]
            if scores[j]>best:best=float(scores[j]);best_weights=weights.copy()
        result['weights']=best_weights/best_weights.sum()
    return result


def meta_predict(model,P):
    if 'inner' in model:return meta_predict(model['inner'],P[:,model['keep']])
    r=model['recipe'];name=r['name']
    if name=='single':return P[:,r['index']]
    if name=='probability':
        p=np.clip(expit(P).mean(1),1e-15,1-1e-15);return logit(p)
    Z=model['mapper'].transform(P)
    if name=='balanced':
        parts=[Z[:,[j for j,f in enumerate(model['families']) if f==family]].mean(1) for family in sorted(set(model['families']))]
        return np.column_stack(parts).mean(1)
    if name=='ridge':return model['model'].decision_function(model['scaler'].transform(Z))
    if name in ['greedy','bagged_greedy']:return Z@model['weights']
    return Z.mean(1)


def describe(model,names):
    result=dict(recipe=model['recipe'],base_names=list(names),families=model['families'])
    if 'inner' in model:
        result['retained_indices']=model['keep'].tolist();result['inner']=describe(model['inner'],np.asarray(names)[model['keep']]);return result
    if 'weights' in model:result['weights']={str(n):float(w) for n,w in zip(names,model['weights'])}
    if 'model' in model:
        result.update(standardized_rank_logit_coefficients={str(n):float(w) for n,w in zip(names,model['model'].coef_[0])},
            intercept=float(model['model'].intercept_[0]))
    if model['recipe']['name']=='single':result['selected_member']=str(names[model['recipe']['index']])
    if 'bag_weights' in model:result['bag_weights']=model['bag_weights']
    return result


def candidates(bank):
    return [dict(name='single',index=j) for j in range(len(bank['names']))]+[dict(name='rank'),dict(name='balanced'),
        dict(name='probability'),dict(name='greedy'),dict(name='bagged_greedy')]+[dict(name='ridge',C=c) for c in [.001,.01,.1]]+[
        dict(name='rank',exclude_family=str(f)) for f in sorted(set(bank['families'])) if len(set(bank['families']))>1]


def choose_post(base,additive,zone,y,cfg):
    best=None
    for alpha in cfg['search_alpha']:
        for mode in cfg['post_modes']:
            if mode!='none' and not zone.any():continue
            params=dict(alpha=alpha,zone=mode);score,cap=postprocess(base,additive,zone,params)
            value=float(roc_auc_score(y,score))
            if best is None or value>best['auc']+1e-12:best=dict(params=params,cap=cap,auc=value)
    return best


def correction_gate(base,additive,zone,y,groups,cfg):
    rows=[];indices=np.arange(len(y))
    folds=min(cfg['post_folds'],int(np.bincount(y,minlength=2).min()))
    if folds<2:return dict(accepted=False,mean_delta=None,fold_bootstrap_ci90=None,folds=[],reason='Insufficient class counts for correction confirmation')
    for k,(a,b) in enumerate(splits(indices,y,groups,folds,cfg['seed']+723)):
        check(cfg);picked=choose_post(base[a],additive[a],zone[a],y[a],cfg)
        pred,_=postprocess(base[b],additive[b],zone[b],picked['params'],picked['cap'])
        delta=float(roc_auc_score(y[b],pred)-roc_auc_score(y[b],base[b]))
        rows.append(dict(fold=k,delta_auc=delta,training_choice=picked,validation_rows=len(b),zone_frauds=int(y[b][zone[b]].sum())))
    deltas=np.array([r['delta_auc'] for r in rows]);rng=np.random.default_rng(cfg['seed']+724)
    means=deltas[rng.integers(0,len(deltas),(2000,len(deltas)))].mean(1);ci=np.quantile(means,[.05,.95])
    accepted=bool(deltas.mean()>cfg['post_min_gain'] and ci[0]>0 and (deltas>0).sum()>=np.ceil(.8*len(deltas)))
    return dict(accepted=accepted,mean_delta=float(deltas.mean()),fold_bootstrap_ci90=ci.tolist(),folds=rows,
        limitation='Conditional correction-layer confirmation after base recipe/policy selection on SELECT; correlated fold estimates, not unbiased whole-pipeline CV or private-score guarantee')


def crossfit_meta(bank,y,groups,cfg,out):
    folder=Path(out);path=folder/'meta_cv.json'
    if path.exists():return load(path)
    P=bank['oof'];ix=bank['ids'];rows=[];options=candidates(bank)
    folds=splits(np.arange(len(ix)),y[ix],groups[ix],cfg['meta_folds'],cfg['seed']+300)
    for r in options:
        check(cfg);metrics=[]
        for a,b in folds:
            model=meta_fit(P[a],y[ix[a]],bank['families'],r,cfg);pred=meta_predict(model,P[b]);metrics.append(float(roc_auc_score(y[ix[b]],pred)))
        row=dict(recipe=r,mean_auc=float(np.mean(metrics)),fold_auc=metrics);rows.append(row);event('META_CV',**row)
    rows.sort(key=lambda r:r['mean_auc'],reverse=True)
    result=dict(rows=rows,conditional='Meta CV conditional on training-side base HPO/OOF bank; SELECT/AUDIT have not supplied labels here')
    dump(path,result);return result


def clean_mask(frame):
    clean=(pd.to_numeric(frame.cvv_retry_count).to_numpy()==0)&(pd.to_numeric(frame.prior_disputes).to_numpy()==0)
    for flag in FLAGS:
        a=frame[flag].astype(str).str.lower().map({'false':False,'true':True,'0':False,'1':True,'0.0':False,'1.0':True})
        assert a.notna().all();clean&=~a.to_numpy(dtype=bool)
    return clean


def zone_fit(frame,y):
    risk=pd.to_numeric(frame.merchant_risk_score).to_numpy();velocity=pd.to_numeric(frame.velocity_score).to_numpy();clean=clean_mask(frame)
    chosen=[];union=np.zeros(len(y),bool)
    for is_clean in [False,True]:
        for vmax in [4.,6.,10.,1e9]:
            eligible=(velocity<=vmax)&(clean if is_clean else True);pos=eligible&(y==1)
            if not pos.any():continue
            rmax=min(40.,float(np.floor(np.nextafter(risk[pos].min(),-np.inf)*10)/10));mask=eligible&(risk<=rmax)
            # Small regions have weak zero-fraud evidence; do not extrapolate from a few examples.
            if mask.sum()<max(50,len(y)*.002) or y[mask].sum():continue
            chosen.append(dict(clean=is_clean,velocity_max=vmax,risk_max=rmax,rows=int(mask.sum())))
    chosen.sort(key=lambda r:r['rows'],reverse=True);rules=[]
    for r in chosen:
        mask=(risk<=r['risk_max'])&(velocity<=r['velocity_max'])&(clean if r['clean'] else True)
        if int((mask&~union).sum())<max(20,len(y)*.0005):continue
        rules.append(r);union|=mask
        if len(rules)==4:break
    return rules


def zone_predict(frame,rules):
    risk=pd.to_numeric(frame.merchant_risk_score).to_numpy();velocity=pd.to_numeric(frame.velocity_score).to_numpy();clean=clean_mask(frame)
    mask=np.zeros(len(frame),bool)
    for r in rules:mask|=(risk<=r['risk_max'])&(velocity<=r['velocity_max'])&(clean if r['clean'] else True)
    return mask


def postprocess(base,additive,zone,params,cap=None):
    left=logit(np.clip(unit(base),1e-6,1-1e-6));right=logit(np.clip(unit(additive),1e-6,1-1e-6))
    gap=left-right
    if cap is None:cap=float(np.quantile(abs(gap),.95))
    score=left+params['alpha']*np.clip(gap,-cap,cap)/(1+abs(left)/3)
    if params['zone']=='soft':score-=1.5*zone
    elif params['zone']=='hard':score=unit(score)-2*zone
    return score,cap


def select(bank,y,groups,frame,roles,cfg,out):
    out=Path(out);frozen=out/'selection_frozen.json'
    if frozen.exists():return load(frozen),joblib.load(out/'selected_meta.joblib')
    report=crossfit_meta(bank,y,groups,cfg,out)
    # Four prequalified meta families; SELECT chooses final inference policy and bounded continuation.
    short=[];seen=set()
    for row in report['rows']:
        key=row['recipe']['name']
        if key in seen:continue
        short.append(row['recipe']);seen.add(key)
        if len(short)==4:break
    nS=len(roles['select']);ys=y[roles['select']]
    zone_rules=zone_fit(frame.iloc[roles['dev']],y[roles['dev']]);zone=zone_predict(frame.iloc[roles['select']],zone_rules)
    additive_index=next(j for j,n in enumerate(bank['names']) if n.startswith('glm_joint_s50'))
    policies={'fold':bank['fold'],'full':bank['full'],'half':.5*(bank['fold']+bank['full'])};rows=[];best=None;best_model=None;best_base=None;best_additive=None
    for recipe in short:
        model=meta_fit(bank['oof'],y[bank['ids']],bank['families'],recipe,cfg)
        for policy,P in policies.items():
            P=P[:nS];base=meta_predict(model,P);additive=P[:,additive_index]
            value=float(roc_auc_score(ys,base));row=dict(recipe=recipe,inference=policy,select_auc=value)
            rows.append(row)
            if best is None or value>best['select_auc']+1e-12:
                best=row;best_model=model;best_base=base;best_additive=additive
    gate=correction_gate(best_base,best_additive,zone,ys,groups[roles['select']],cfg)
    picked=choose_post(best_base,best_additive,zone,ys,cfg)
    if not gate['accepted']:
        score,cap=postprocess(best_base,best_additive,zone,dict(alpha=0.,zone='none'))
        picked=dict(params=dict(alpha=0.,zone='none'),cap=cap,auc=float(roc_auc_score(ys,score)))
    best=dict(**best,post=picked['params'],cap=picked['cap'],select_after_correction=picked['auc'],correction_gate=gate)
    dump(out/'correction_gate.json',gate)
    best=dict(**best,additive_index=additive_index,zone_rules=zone_rules,base_names=bank['names'].tolist(),
        meta_cv=report['rows'][0],selection_scope='DEV learns models/meta candidates; SELECT chooses recipe/policy/postprocessing; AUDIT excluded',
        no_V4_anchor=True,public_auc=None)
    joblib.dump(best_model,out/'selected_meta.joblib',compress=3);dump(out/'selection_candidates.json',rows)
    dump(out/'selected_meta_weights.json',describe(best_model,bank['names']))
    with np.errstate(invalid='ignore',divide='ignore'):
        corr=np.corrcoef(np.column_stack([rankdata(bank['oof'][:,j]) for j in range(bank['oof'].shape[1])]),rowvar=False)
    dump(out/'base_rank_correlations.json',dict(names=bank['names'].tolist(),conditional_OOF=True,
        correlation=[[float(v) if np.isfinite(v) else None for v in row] for row in corr]))
    dump(frozen,best)
    event('NEW_SELECTION_FROZEN',**best)
    return best,best_model


def inference(bank,frozen,model,frame,apply_indices,zone_rules=None):
    P=bank['fold'] if frozen['inference']=='fold' else bank['full'] if frozen['inference']=='full' else .5*(bank['fold']+bank['full'])
    base=meta_predict(model,P);additive=P[:,frozen['additive_index']]
    zone=zone_predict(frame.iloc[apply_indices],frozen['zone_rules'] if zone_rules is None else zone_rules)
    score,_=postprocess(base,additive,zone,frozen['post'],frozen['cap'])
    return score,base,zone
