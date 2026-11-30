import gc,time,traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from .core import check,Paused,dump,load,npz,read,sha,signature,splits
from .learners import parameters
from .trace import event


def tune(ctx,train,spec,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);chosen=folder/'chosen.json'
    if chosen.exists():return load(chosen)
    a,b=splits(train,ctx.y,ctx.groups,5 if not ctx.cfg['smoke'] else 2,ctx.cfg['seed']+70)[0]
    it,iv=train[a],train[b];records=[];start=time.monotonic()
    trials=1 if spec['family']=='nb' else ctx.cfg['hpo_trials']
    for k in range(trials):
        check(ctx.cfg);cp=folder/f'trial_{k}.json'
        if cp.exists():records.append(load(cp));continue
        if records and time.monotonic()-start>=ctx.cfg['hpo_seconds']:break
        p=parameters(spec,ctx.cfg,k);maximum=ctx.cfg['epochs'] if spec['family']=='tabm' else ctx.cfg['rounds']
        try:
            model,pred,count,info=ctx.fit(it,iv,spec,p,ctx.cfg['seed'],maximum,True,folder/f'trial_{k}')
            row=dict(trial=k,status='COMPLETE',params=p,rounds=count,auc=float(roc_auc_score(ctx.y[iv],pred)),info=info)
            npz(folder/f'trial_{k}_prediction.npz',ids=iv,score=pred);del model;gc.collect()
        except Paused:raise
        except Exception as e:
            row=dict(trial=k,status='FAILED',params=p,error=repr(e),traceback=traceback.format_exc());event('HPO_TRIAL_FAILED',model=spec['name'],**row)
        dump(cp,row);records.append(row);event('HPO_TRIAL',model=spec['name'],**row)
    good=[r for r in records if r['status']=='COMPLETE']
    if not good:raise RuntimeError('No successful HPO trial for '+spec['name']+'; see '+str(folder))
    best=max(good,key=lambda r:r['auc']);result=dict(spec=spec,params=best['params'],rounds=best['rounds'],
        inner_auc=best['auc'],training_rows=len(train),training_hash=signature(train.tolist()),
        note='Global HPO inside supplied DEV/full training partition. Later internal OOF is conditional on this choice; AUDIT excluded in DEV stage.')
    dump(chosen,result);ctx.release();return result


def fit_task(ctx,train,apply,choice,seed,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);path=folder/'prediction.npz';marker=folder/'done.json'
    sig=signature(dict(train=train.tolist(),apply=apply.tolist(),choice=choice,seed=seed))
    if marker.exists():
        old=load(marker);assert old['signature']==sig and sha(path)==old['prediction_sha256'],'Cached prediction/source mismatch'
        assert sha(folder/'model.joblib')==old['model_sha256'],'Corrupt completed model'
        d=read(path);assert np.array_equal(d['ids'],apply);event('FIT_REUSED',path=str(folder));return d['score']
    check(ctx.cfg)
    model,pred,count,info=ctx.fit(train,apply,choice['spec'],choice['params'],seed,choice['rounds'],False,folder)
    temporary=folder/'model.joblib.tmp';joblib.dump(model,temporary,compress=3);temporary.replace(folder/'model.joblib')
    npz(path,ids=apply,score=pred)
    dump(marker,dict(signature=sig,prediction_sha256=sha(path),model_sha256=sha(folder/'model.joblib'),rounds=count,
        training_rows=len(train),apply_rows=len(apply),model=choice['spec']['name'],seed=seed,info=info))
    for p in folder.glob('neural_*.pt'):p.unlink()
    del model;gc.collect();return pred


def train_bank(ctx,train,apply,specs,folder,locked=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);bankpath=folder/'bank.npz';marker=folder/'done.json'
    sig=signature(dict(train=train.tolist(),apply=apply.tolist(),specs=specs,seeds=ctx.cfg['model_seeds'],locked=locked))
    if marker.exists():
        old=load(marker);assert old['signature']==sig and sha(bankpath)==old['sha256'];event('BANK_REUSED',path=str(folder));return read(bankpath),load(folder/'choices.json')
    choices=[]
    # Parallel families use separate GPU locks; dense designs remain RAM-only and bounded.
    def choose(spec):
        if locked is not None:return next(r for r in locked if r['spec']['name']==spec['name'])
        return tune(ctx,train,spec,folder/'hpo'/spec['name'])
    with ThreadPoolExecutor(max_workers=2) as pool:choices=list(pool.map(choose,specs))
    dump(folder/'choices.json',choices);ctx.release()
    members=[(choice,seed) for choice in choices for seed in ctx.cfg['model_seeds']]
    names=[choice['spec']['name']+f'__s{seed}' for choice,seed in members]
    families=[choice['spec']['family'] for choice,seed in members]
    oof=np.full((len(train),len(members)),np.nan);testparts=[]
    if ctx.cfg['final_crossfit'] or locked is None:
        for k,(a,b) in enumerate(splits(train,ctx.y,ctx.groups,ctx.cfg['folds'],ctx.cfg['seed']+100)):
            check(ctx.cfg);external=np.r_[train[b],apply]
            def one(pair):
                j,(choice,seed)=pair
                pred=fit_task(ctx,train[a],external,choice,seed,folder/'crossfit'/f'fold_{k}'/names[j]);return j,pred
            with ThreadPoolExecutor(max_workers=2) as pool:result=list(pool.map(one,enumerate(members)))
            part=np.empty((len(apply),len(members)))
            for j,p in result:oof[b,j]=p[:len(b)];part[:,j]=p[len(b):]
            testparts.append(part);ctx.release();event('BANK_FOLD_COMPLETE',folder=str(folder),fold=k,members=len(members))
        assert np.isfinite(oof).all()
    else:raise ValueError('This release requires final crossfit so final meta has training-side predictions')
    full=np.empty((len(apply),len(members)))
    def refit(pair):
        j,(choice,seed)=pair
        return j,fit_task(ctx,train,apply,choice,seed,folder/'refit'/names[j])
    with ThreadPoolExecutor(max_workers=2) as pool:result=list(pool.map(refit,enumerate(members)))
    for j,p in result:full[:,j]=p
    fold=np.mean(testparts,axis=0);ctx.release()
    npz(bankpath,ids=train,apply_ids=apply,oof=oof,fold=fold,full=full,names=np.array(names),families=np.array(families))
    dump(marker,dict(signature=sig,sha256=sha(bankpath),members=len(members),train_rows=len(train),apply_rows=len(apply),
        conditional_OOF='Conditional on training-side HPO choices. No claim of nested base-model HPO CV.',
        model_refits='All retained members fit on every supplied training row',apply_labels_used=False))
    return read(bankpath),choices
