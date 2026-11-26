"""Nested selection of bounded rank innovations over the user's fixed streams."""
import numpy as np
from pathlib import Path
from scipy.special import logit
from scipy.stats import rankdata,t
from sklearn.model_selection import StratifiedKFold,GroupKFold
from s6e11_rank_v7.recipes import percentile,rank_logit
from s6e11_rank_v7.debug import event
from .data import dump,load,sha


def auc(y,score):
    n=int(np.sum(y));m=len(y)-n
    if not n or not m:raise ValueError('Each validation fold must contain both classes')
    ranks=rankdata(score,method='average')
    return float((ranks[y==1].sum()-n*(n+1)/2)/(n*m))


def views(P,names,families):
    out={name:P[:,j] for j,name in enumerate(names)}
    ranks=np.column_stack([percentile(P[:,j]) for j in range(P.shape[1])]);family=[]
    for group in sorted(set(families)-{'anchor'}):
        ix=[j for j,v in enumerate(families) if v==group]
        if ix:
            values=ranks[:,ix].mean(1);out['consensus::'+group]=values;family.append(values)
    if family:out['consensus::balanced']=np.column_stack(family).mean(1)
    if P.shape[1]>1:out['consensus::probability']=P[:,1:].mean(1)
    return out


def sample(y,maximum,seed):
    if len(y)<=maximum:return np.arange(len(y))
    rng=np.random.default_rng(seed);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    # Keep every rare fraud; uniformly sample negatives only. AUC needs no prior weighting.
    maximum=max(maximum,len(pos)+1)
    return np.r_[pos,rng.choice(neg,min(maximum-len(pos),len(neg)),replace=False)]


def overlay(base,alternative,z,p,cap):
    return prepared_overlay(rank_logit(base),rank_logit(alternative),percentile(base),percentile(alternative),z,p,cap)


def prepared_overlay(left,right,rankbase,rankalt,z,p,cap):
    if p['mode']=='rank_mix':score=(1-p['alpha'])*rankbase+p['alpha']*rankalt
    else:
        delta=np.clip(right-left,-cap,cap)
        damp=1 if p['tail']==0 else 1+abs(left)/p['tail'];score=left+p['alpha']*delta/damp
    if p['zone']=='soft':score=rank_logit(score)-1.5*z
    elif p['zone']=='hard':
        # Strict separation without creating ties or doing an unnecessary intermediate sort.
        score=score-(float(np.ptp(score))+1)*z
    return score


def predict(P,names,families,z,recipe):
    result=P[:,0].copy();options=views(P,names,families)
    for step in recipe['steps']:result=overlay(result,options[step['alternative']],z,step,step['cap'])
    return result


def fit(P,y,names,families,z,cfg,seed):
    ix=sample(y,cfg['search_rows'],seed);yy=y[ix];zz=z[ix];full_options=views(P,names,families)
    options={name:values[ix] for name,values in full_options.items()}
    full=P[:,0].copy();current=full[ix];steps=[];summaries=[]
    for stage in range(cfg['correction_stages']):
        baseline=auc(yy,current);full_baseline=auc(y,full);rankbase=percentile(full)[ix]
        ranked=[]
        for name,values in options.items():
            if name==names[0]:continue
            quick=auc(yy,.85*rankbase+.15*percentile(full_options[name])[ix])
            ranked.append((quick,auc(yy,values),name))
        ranked.sort(reverse=True);short=[r[2] for r in ranked[:cfg['shortlist']]]
        # Keep family-balanced consensus as a fixed diversity control.
        if 'consensus::balanced' in options and 'consensus::balanced' not in short:short.append('consensus::balanced')
        best=None;records=[];left=rank_logit(full)[ix];top=[]
        def retain(value,choice):
            top.append((value,choice));top.sort(key=lambda x:x[0],reverse=True)
            del top[20:]
        zone_modes=['none','soft','hard'] if zz.any() else ['none']
        for name in short:
            alternative=options[name];right=rank_logit(full_options[name])[ix];rankalt=percentile(full_options[name])[ix];gap=right-left
            for q in cfg['quantiles']:
                cap=float(np.quantile(abs(gap),q))
                for alpha in cfg['alphas']:
                    for tail in cfg['tails']:
                        for zone in zone_modes:
                            if alpha==0 and (name!=short[0] or q!=cfg['quantiles'][0] or tail!=cfg['tails'][0]):continue
                            choice=dict(mode='residual',alternative=name,alpha=alpha,quantile=q,tail=tail,zone=zone,cap=cap)
                            score=prepared_overlay(left,right,rankbase,rankalt,zz,choice,cap);value=auc(yy,score)
                            retain(value,choice)
                            if best is None or value>best['auc']+1e-12:best=dict(auc=value,choice=choice)
            for alpha in [.1,.25,.5,.75,1.2]:
                for zone in zone_modes:
                    choice=dict(mode='rank_mix',alternative=name,alpha=alpha,quantile=1.,tail=0.,zone=zone,cap=0.)
                    value=auc(yy,prepared_overlay(left,right,rankbase,rankalt,zz,choice,0.))
                    retain(value,choice)
                    if best is None or value>best['auc']+1e-12:best=dict(auc=value,choice=choice)
            records.append(dict(alternative=name,solo_auc=auc(yy,alternative)))
        # Confirm shortlisted recipes on EVERY supplied training row before committing a step.
        confirmed=None
        for approximate,raw_choice in top:
            choice=dict(raw_choice)
            if choice['mode']=='residual':choice['cap']=float(np.quantile(abs(rank_logit(full_options[choice['alternative']])-rank_logit(full)),choice['quantile']))
            score=overlay(full,full_options[choice['alternative']],z,choice,choice['cap']);value=auc(y,score)
            if confirmed is None or value>confirmed['auc']+1e-12:confirmed=dict(auc=value,choice=choice,approximate_auc=approximate)
        summary=dict(stage=stage,training_auc_before=full_baseline,winner=confirmed,shortlist=records,search_rows=len(ix),
            all_training_positives_retained=int(yy.sum())==int(y.sum()),confirmation_rows=len(P));summaries.append(summary)
        event('CORRECTION_SEARCH',**summary)
        if confirmed is None or confirmed['auc']<full_baseline+cfg['stage_min_delta']:break
        choice=dict(confirmed['choice'])
        steps.append(choice)
        full=overlay(full,full_options[choice['alternative']],z,choice,choice['cap'])
        current=full[ix]
    return dict(steps=steps,training_search=summaries,train_rows=len(P),conditional_auc=auc(y,full))


def nested(P,y,names,families,z,groups,cfg):
    n=cfg['outer_folds']
    if len(np.unique(groups))==len(groups):splits=StratifiedKFold(n,shuffle=True,random_state=cfg['seed']).split(P,y)
    else:splits=GroupKFold(n).split(P,y,groups)
    rows=[];oof=np.empty(len(y));baseline_oof=np.empty(len(y))
    for fold,(it,iv) in enumerate(splits):
        cp=Path(cfg['out'])/'search'/f'outer_{fold}.json' if cfg.get('out') else None
        npz=cp.with_suffix('.npz') if cp else None
        if cp and cp.exists():
            row=load(cp);assert sha(npz)==row['prediction_sha256'],'Corrupt outer-fold checkpoint'
            with np.load(npz) as d:
                assert np.array_equal(d['valid'],iv);score=d['score']
            event('OUTER_FOLD_REUSED',fold=fold)
        else:
            recipe=fit(P[it],y[it],names,families,z[it],cfg,cfg['seed']+fold)
            score=predict(P[iv],names,families,z[iv],recipe);base=auc(y[iv],P[iv,0]);value=auc(y[iv],score)
            row=dict(fold=fold,train_rows=len(it),valid_rows=len(iv),baseline_auc=base,auc=value,delta=value-base,recipe=recipe)
            if cp:
                cp.parent.mkdir(parents=True,exist_ok=True);tmp=npz.with_suffix('.tmp')
                with tmp.open('wb') as f:np.savez_compressed(f,valid=iv,score=score)
                tmp.replace(npz);row['prediction_sha256']=sha(npz);dump(cp,row)
        rows.append(row);oof[iv]=percentile(score);baseline_oof[iv]=percentile(P[iv,0]);event('OUTER_FOLD',**row)
    delta=np.array([r['delta'] for r in rows]);mean=float(delta.mean());se=float(delta.std(ddof=1)/np.sqrt(n));bound=float(t.ppf(.95,n-1)*se)
    accepted=bool(mean>=cfg['minimum_delta'] and int((delta>0).sum())>=n-1 and mean-bound>0)
    report=dict(folds=rows,mean_delta=mean,positive_folds=int((delta>0).sum()),fold_t_ci90=[mean-bound,mean+bound],accepted=accepted,
        caveat='Nested correction search on historical SELECT; fold-t interval is a heuristic, not fresh independent CV of base-model history')
    return report,oof,baseline_oof
