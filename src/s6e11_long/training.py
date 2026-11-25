"""Resumable tuning and complete nested base-to-meta pipeline fits."""
import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import optuna
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss,brier_score_loss
from scipy.special import expit

from s6e11_v6.core import check_budget,Paused,dump,atomic_npz,hash_object,digest
from s6e11_v6.lineage import splits
from .config import recipes
from .learners import default_params,suggest
from . import meta


def scores(y,p):
    q=expit(p)
    return dict(auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),
        logloss=float(log_loss(y,q,labels=[0,1])),brier=float(brier_score_loss(y,q)))


def read(path):
    with np.load(path) as d:return {k:d[k] for k in d.files}


def prune_design_arrays(ctx):
    """Completed predictions/models remain; replaceable dense/sparse designs do not fill Kaggle disk."""
    gc.collect()
    for folder in ctx.design.root.iterdir():
        if not folder.is_dir():continue
        for name in ['train.joblib','apply.joblib','train.npz','apply.npz']:
            path=folder/name
            if path.exists():
                try:path.unlink()
                except PermissionError:pass


def tune(ctx,train,spec,folder,trials,seconds,seed):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);path=folder/'chosen.json'
    if path.exists():return json.loads(path.read_text())
    cfg=ctx.cfg;a,b=splits(train,ctx.y,ctx.bank.groups,5 if not cfg['smoke'] else 2,seed,True)[0]
    it,iv=train[a],train[b]
    store=optuna.storages.RDBStorage('sqlite:///'+str((folder/'study.db').resolve()).replace('\\','/'))
    study=optuna.create_study(study_name=spec['name'],direction='maximize',storage=store,
        sampler=optuna.samplers.TPESampler(seed=seed),load_if_exists=True)
    try:
        for t in study.trials:
            if t.state==optuna.trial.TrialState.RUNNING:study.tell(t.number,state=optuna.trial.TrialState.FAIL)
        if not study.trials:study.enqueue_trial(default_params(spec,cfg['smoke']))
        while sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials)<trials:
            check_budget();spent=sum(t.user_attrs.get('seconds',0.) for t in study.trials)
            if (spent>=seconds or time.time()>=cfg.get('search_wall_deadline',float('inf'))) and study.best_trials:break
            if len(study.trials)>=max(4,2*trials+3):break
            t=study.ask();p=suggest(t,spec,cfg);start=time.monotonic()
            try:
                maximum=cfg['ebm_rounds'] if spec['family']=='M7' else cfg['tree_rounds']
                model,pred,count,info=ctx.fit(it,iv,spec,p,seed,maximum,True)
                value=float(roc_auc_score(ctx.y[iv],pred));t.set_user_attr('params_complete',p);t.set_user_attr('rounds',count)
                t.set_user_attr('metrics',scores(ctx.y[iv],pred));t.set_user_attr('info',info)
                if not study.best_trials or value>study.best_value:
                    atomic_npz(folder/'inner_best.npz',ids=iv,score=pred);joblib.dump(model,folder/'best_trial.joblib')
                del model;t.set_user_attr('seconds',time.monotonic()-start);study.tell(t,value)
            except Paused:raise
            except Exception as e:
                t.set_user_attr('failure',repr(e));t.set_user_attr('seconds',time.monotonic()-start);study.tell(t,state=optuna.trial.TrialState.FAIL)
                print('TRIAL FAILED',spec['name'],repr(e),flush=True)
            records=[dict(number=u.number,state=u.state.name,value=u.value,params=u.user_attrs.get('params_complete',u.params),
                rounds=u.user_attrs.get('rounds'),seconds=u.user_attrs.get('seconds',0.),failure=u.user_attrs.get('failure')) for u in study.trials]
            dump(folder/'trials.json',records)
            spent=sum(r['seconds'] for r in records)
            if spent>=seconds and study.best_trials:break
        if not study.best_trials:raise RuntimeError('No successful tuning trial: '+spec['name'])
        best=study.best_trial;p=best.user_attrs['params_complete'];rounds=[best.user_attrs['rounds']]
        if cfg['hpo_round_confirm']>1 and spec['family'] not in ['M0','M1','M2']:
            for k,(a,b) in enumerate(splits(train,ctx.y,ctx.bank.groups,3,seed+11,True)[1:cfg['hpo_round_confirm']]):
                cp=folder/f'round_confirm_{k}.json'
                if cp.exists():rounds.append(json.loads(cp.read_text())['rounds']);continue
                model,pred,count,_=ctx.fit(train[a],train[b],spec,p,seed,ctx.cfg['ebm_rounds'] if spec['family']=='M7' else cfg['tree_rounds'],True)
                dump(cp,dict(rounds=count,auc=float(roc_auc_score(ctx.y[train[b]],pred)),scope='inside tuning training partition'));rounds.append(count);del model
        result=dict(spec=spec,params=p,rounds=int(np.median(rounds)),rounds_observed=rounds,inner_auc=best.value,
            complete_trials=sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials),
            seconds=sum(t.user_attrs.get('seconds',0.) for t in study.trials),
            train_hash=hash_object(train.tolist()),scope='INNER within supplied partition; no supplied external validation labels used')
        dump(path,result);return result
    finally:store.remove_session();store.engine.dispose()


def screen_and_shortlist(ctx,roles,progress):
    cfg=ctx.cfg;root=ctx.out/'research';root.mkdir(exist_ok=True);lock=root/'library.json'
    if lock.exists():return json.loads(lock.read_text())
    records=json.loads((root/'screen.json').read_text()) if (root/'screen.json').exists() else []
    train,valid=roles['inner_train'],roles['inner_valid'];start=time.monotonic()
    for spec in recipes():
        if any(r['spec']['name']==spec['name'] for r in records):continue
        check_budget();progress['phase']='screen '+spec['name']
        spent=sum(r.get('seconds',0.) for r in records)
        if spent>=cfg['screen_seconds'] and len({r['spec']['family'] for r in records})>=8:break
        p=default_params(spec,cfg['smoke']);begin=time.monotonic()
        try:
            model,pred,count,info=ctx.fit(train,valid,spec,p,cfg['seed'],cfg['ebm_rounds'] if spec['family']=='M7' else cfg['screen_rounds'],True)
            if spec['family']=='M0':atomic_npz(root/'reference.npz',ids=valid,score=pred)
            ref=read(root/'reference.npz')['score']
            blended=[(float(roc_auc_score(ctx.y[valid],(1-w)*ref+w*pred)),w) for w in [0.,.1,.25,.5,1.]]
            value,w=max(blended)
            rec=dict(spec=spec,status='COMPLETE',params=p,rounds=count,**scores(ctx.y[valid],pred),blend_auc=value,blend_weight=w,
                seconds=time.monotonic()-begin,train_rows=len(train),sampling=info)
            atomic_npz(root/(spec['name']+'.npz'),ids=valid,score=pred);del model
            print('SCREEN',spec['name'],rec['auc'],rec['blend_auc'],flush=True)
        except Paused:raise
        except Exception as e:
            if spec['family']=='M0':raise
            rec=dict(spec=spec,status='FAILED',error=repr(e),seconds=time.monotonic()-begin)
            print('SCREEN FAILED',spec['name'],repr(e),flush=True)
        records.append(rec);dump(root/'screen.json',records)
        prune_design_arrays(ctx)
    candidates=[]
    for family in ['M0','M1','M2','M3','M4','M5','M6','M7']:
        rows=[r for r in records if r['spec']['family']==family and r['status']=='COMPLETE']
        if rows:candidates.append(max(rows,key=lambda r:(r['blend_auc'],r['auc'])))
    # Broad HPO only defines the frozen library; outer/local fits retune from defaults.
    progress['phase']='broad HPO parallel families'
    ledger=json.loads((ctx.out/'phase_time.json').read_text()) if (ctx.out/'phase_time.json').exists() else {}
    broad_spent=sum(v for k,v in ledger.items() if k.startswith('broad HPO'))
    cfg['search_wall_deadline']=min(time.time()+max(0,cfg['broad_seconds']-broad_spent),cfg.get('total_deadline',float('inf'))-cfg['final_reserve_hours']*3600)
    def broad(record):
        spec=record['spec']
        try:return tune(ctx,roles['fit'],spec,root/'broad'/spec['name'],cfg['broad_trials'][spec['family']],cfg['family_seconds'][spec['family']],cfg['seed'])
        except Paused:raise
        except Exception as e:return dict(spec=spec,failure=repr(e))
    with ThreadPoolExecutor(max_workers=2) as executor:broad_results=list(executor.map(broad,candidates))
    cfg.pop('search_wall_deadline',None);dump(root/'broad_summary.json',broad_results);prune_design_arrays(ctx)
    if cfg['learning_curves']:
        candidates0=[r for r in broad_results if 'failure' not in r and r['spec']['family']=='M3']
        if candidates0 and not (root/'learning_curves.json').exists():
            from .meta import row_subset
            record=candidates0[0];curve=[]
            for fraction in [.5,.8,1.]:
                check_budget()
                if time.time()>=cfg.get('total_deadline',float('inf'))-cfg['final_reserve_hours']*3600:
                    curve.append(dict(status='DEFERRED_RESERVE',fraction=fraction));break
                ix=row_subset(ctx.y[train],int(len(train)*fraction),cfg['seed'])
                model,pred,count,_=ctx.fit(train[ix],valid,record['spec'],record['params'],cfg['seed'],cfg['screen_rounds'],True)
                curve.append(dict(fraction=fraction,rows=len(ix),rounds=count,metrics=scores(ctx.y[valid],pred),scope='adaptive FIT diagnostic only'));del model
                prune_design_arrays(ctx)
            dump(root/'learning_curves.json',curve)
    ref_record=next(r for r in broad_results if r['spec']['family']=='M0')
    if 'failure' in ref_record:raise RuntimeError('Reference GLM broad tuning failed: '+ref_record['failure'])
    if 'failure' not in ref_record:
        ref=read(root/'broad'/ref_record['spec']['name']/'inner_best.npz')
        for record in candidates:
            path=root/'broad'/record['spec']['name']/'inner_best.npz'
            if not path.exists():record['eligible_for_library']=False;continue
            values=read(path);assert np.array_equal(ref['ids'],values['ids'])
            probes=[(roc_auc_score(ctx.y[values['ids']],(1-w)*ref['score']+w*values['score']),w) for w in [0,.1,.25,.5,1.]]
            record['blend_auc'],record['blend_weight']=map(float,max(probes));record['auc']=float(roc_auc_score(ctx.y[values['ids']],values['score']))
            record['ranking_source']='matched broad INNER predictions'
    dump(root/'shortlist_metrics.json',candidates)
    good=[r for r in candidates if r['spec']['family']!='M0' and r.get('eligible_for_library',True)]
    good.sort(key=lambda r:(r['blend_auc'],r['auc']),reverse=True)
    remaining_hours=max(0.,(cfg['total_deadline']-time.time())/3600) if 'total_deadline' in cfg else cfg.get('remaining_total_hours',26.)
    def forecast(items,seeds):
        # Conservative rough forecast; teacher/preprocess and nested repetitions included.
        base=sum(r['seconds']*(cfg['sampling_bags'] if r['spec']['keep']<1 else 1) for r in items)+next(r['seconds'] for r in candidates if r['spec']['family']=='M0')
        return 2.0*base*(cfg['outer_folds']*(cfg['base_folds']+1)+2*(cfg['base_folds']+1))*seeds/3600
    selected=good[:cfg['max_new']];seeds=cfg['model_seeds'];estimated=forecast(selected,len(seeds))
    fallback=not cfg['smoke'] and estimated>max(1.,remaining_hours-cfg['final_reserve_hours'])
    if fallback:selected=good[:2];seeds=seeds[:1];estimated=forecast(selected,1)
    reference=next(r['spec'] for r in candidates if r['spec']['family']=='M0')
    result=dict(recipes=[reference]+[r['spec'] for r in selected],model_seeds=seeds,
        resource_scope='RESOURCE_FALLBACK_2_NEW_1_SEED' if fallback else 'LONG',estimated_pipeline_hours=estimated,
        estimate_caveat='Rough linear extrapolation, not a measured runtime guarantee; completed stage caps remain authoritative',
        selection='INNER solo and fixed reference blend; frozen library adaptive history disclosed',
        failed=[r for r in records if r['status']=='FAILED'],
        not_screened=[s['name'] for s in recipes() if not any(r['spec']['name']==s['name'] for r in records)],
        deferred=['neural/LLM/foundation/source transfer/SMOTE/focal/regime MoE are outside this main'],
        broad_parameters_reused_in_outer=False)
    dump(lock,result);return result


def fit_task(ctx,train,apply,chosen,seed,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);path=folder/'prediction.npz'
    signature=dict(train=hash_object(train.tolist()),apply=hash_object(apply.tolist()),spec=chosen['spec'],params=chosen['params'],seed=seed,rounds=chosen['rounds'])
    if path.exists():
        manifest=json.loads((folder/'manifest.json').read_text());assert manifest['signature']==signature
        assert digest(path)==manifest['prediction_sha256'],'Corrupt cached prediction: '+str(path)
        d=read(path);assert np.array_equal(d['ids'],apply);return d['score']
    samples=[];details=[];count=ctx.cfg['sampling_bags'] if chosen['spec']['keep']<1 else 1
    for bag in range(count):
        cp=folder/f'bag_{bag}.npz';mp=folder/f'model_{bag}.joblib'
        if cp.exists() and mp.exists() and (folder/f'bag_{bag}.json').exists():
            info=json.loads((folder/f'bag_{bag}.json').read_text());assert info['prediction_sha256']==digest(cp) and info['model_sha256']==digest(mp),'Corrupt completed bag'
            d=read(cp);assert np.array_equal(d['ids'],apply);samples.append(d['score']);details.append(info);continue
        model,pred,rounds,info=ctx.fit(train,apply,chosen['spec'],chosen['params'],seed+bag*7919,chosen['rounds'],False)
        joblib.dump(model,mp);atomic_npz(cp,ids=apply,score=pred)
        dump(folder/f'bag_{bag}.json',dict(info=info,model_sha256=digest(mp),prediction_sha256=digest(cp)));samples.append(pred);details.append(json.loads((folder/f'bag_{bag}.json').read_text()));del model
    p=np.mean(samples,axis=0);atomic_npz(path,ids=apply,score=p)
    dump(folder/'manifest.json',dict(signature=signature,prediction_sha256=digest(path),bags=details,
        preprocessing='designs/transform.joblib + featurebank + supplied training IDs/labels; preserve whole run and original input',
        conditional_crossfit='Rounds/parameters frozen before these fits; no apply labels used in fitting'))
    return p


def pipeline(ctx,train,apply,library,folder,locked_meta=None):
    """All learned base/meta decisions are functions of train; apply labels are never accessed."""
    cfg=ctx.cfg;folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);path=folder/'result.npz'
    sig=dict(train=hash_object(train.tolist()),apply=hash_object(apply.tolist()),recipes=library['recipes'],seeds=library['model_seeds'],locked_meta=locked_meta)
    if path.exists():
        info=json.loads((folder/'done.json').read_text());assert info['signature']==sig and digest(path)==info['sha256'];return read(path)
    choices=[]
    for spec in library['recipes']:
        check_budget();choices.append(tune(ctx,train,spec,folder/'local_hpo'/spec['name'],cfg['local_trials'],cfg['local_seconds'],cfg['seed']))
    prune_design_arrays(ctx)
    splits0=splits(train,ctx.y,ctx.bank.groups,cfg['base_folds'],cfg['seed']+129,True)
    oof=np.full((len(train),len(choices)),np.nan);fold_test=[]
    for k,(a,b) in enumerate(splits0):
        external=np.r_[train[b],apply]
        def fit_one(pair):
            j,choice=pair;parts=[]
            for seed in library['model_seeds']:parts.append(fit_task(ctx,train[a],external,choice,seed,folder/'crossfit'/f'fold_{k}'/choice['spec']['name']/f'seed_{seed}'))
            return j,np.mean(parts,axis=0)
        with ThreadPoolExecutor(max_workers=2) as executor:preds=list(executor.map(fit_one,enumerate(choices)))
        apps=np.empty((len(apply),len(choices)))
        for j,p in preds:oof[b,j]=p[:len(b)];apps[:,j]=p[len(b):]
        fold_test.append(apps);prune_design_arrays(ctx)
    assert np.isfinite(oof).all();fold_base=np.mean(fold_test,axis=0)
    atomic_npz(folder/'base_oof.npz',ids=train,score=oof)
    def refit_one(pair):
        j,choice=pair;parts=[fit_task(ctx,train,apply,choice,seed,folder/'refit'/choice['spec']['name']/f'seed_{seed}') for seed in library['model_seeds']]
        return j,np.mean(parts,axis=0)
    with ThreadPoolExecutor(max_workers=2) as executor:refitted=list(executor.map(refit_one,enumerate(choices)))
    full_base=np.empty_like(fold_base)
    for j,p in refitted:full_base[:,j]=p
    prune_design_arrays(ctx)
    recipe=locked_meta or meta.choose(oof,ctx.y[train],ctx.bank.groups[train],cfg,folder/'meta_selection')
    model=meta.fit_recipe(oof,ctx.y[train],recipe,cfg,True,groups=ctx.bank.groups[train]);joblib.dump(model,folder/'meta.joblib');dump(folder/'meta_recipe.json',recipe)
    fold_score=meta.predict(model,fold_base);full_score=meta.predict(model,full_base)
    # Same score-space averaging convention is validated and replayed at final.
    atomic_npz(path,ids=apply,fold=fold_score,full=full_score,half=.5*(fold_score+full_score),
        base_full=full_base,base_fold=fold_base,names=np.array([r['spec']['name'] for r in choices]))
    dump(folder/'done.json',dict(signature=sig,sha256=digest(path),meta_recipe=recipe,
        lineage='Outer apply IDs excluded from every local HPO/teacher/base/meta fit; internal OOF conditional on locally selected parameters',
        training_rows=len(train),apply_rows=len(apply),public_auc=None))
    return read(path)


def confirm_pipeline(ctx,roles,library,progress):
    root=ctx.out/'confirmation';root.mkdir(exist_ok=True);path=root/'report.json'
    if path.exists():return json.loads(path.read_text())
    train=roles['fit'];parts=[]
    for k,(a,b) in enumerate(splits(train,ctx.y,ctx.bank.groups,ctx.cfg['outer_folds'],ctx.cfg['seed']+105,True)):
        progress['phase']=f'whole pipeline outer fold {k+1}'
        result=pipeline(ctx,train[a],train[b],library,root/f'outer_{k}')
        y=ctx.y[train[b]];reference=result['base_full'][:,0]
        ablations=[];base=read(root/f'outer_{k}'/'base_oof.npz')['score'];uniform=np.random.default_rng(ctx.cfg['seed']+k)
        pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);pair_pos=uniform.choice(pos,3000 if ctx.cfg['smoke'] else 200000);pair_neg=uniform.choice(neg,len(pair_pos))
        reference_pairs=(reference[pair_pos]>reference[pair_neg]).astype(float)+.5*(reference[pair_pos]==reference[pair_neg])
        candidate_pairs=(result['full'][pair_pos]>result['full'][pair_neg]).astype(float)+.5*(result['full'][pair_pos]==result['full'][pair_neg])
        for j in range(1,len(library['recipes'])):
            check_budget()
            if time.time()>=ctx.cfg.get('total_deadline',float('inf'))-ctx.cfg['final_reserve_hours']*3600:
                ablations.append(dict(status='DEFERRED_FINAL_RESERVE',removed=library['recipes'][j]['name']));continue
            keep=[c for c in range(base.shape[1]) if c!=j]
            recipe=meta.choose(base[:,keep],ctx.y[train[a]],ctx.bank.groups[train[a]],ctx.cfg,root/f'outer_{k}'/f'leave_out_{j}')
            model=meta.fit_recipe(base[:,keep],ctx.y[train[a]],recipe,ctx.cfg,groups=ctx.bank.groups[train[a]])
            p=meta.predict(model,result['base_full'][:,keep]);auc=float(roc_auc_score(y,p))
            ablations.append(dict(removed=library['recipes'][j]['name'],auc_without=auc,
                marginal_auc_with=float(roc_auc_score(y,result['full'])-auc),variant='full-refit',scope='diagnostic; frozen library is not changed'))
        parts.append(dict(fold=k,train_rows=len(a),valid_rows=len(b),valid_positive=int(y.sum()),
            reference_auc=float(roc_auc_score(y,reference)),
            leave_one_out=ablations,uniform_pair_diagnostics=dict(pairs=len(pair_pos),
                estimated_delta=float(np.mean(candidate_pairs-reference_pairs)),repaired=int(np.sum(candidate_pairs>reference_pairs)),broken=int(np.sum(candidate_pairs<reference_pairs))),
            variants={name:dict(**scores(y,result[name]),delta=float(roc_auc_score(y,result[name])-roc_auc_score(y,reference))) for name in ['fold','full','half']}))
    # This reports evidence; immutable library is not repeatedly altered to chase it.
    report=dict(folds=parts,scope='whole base-to-meta pipeline, FIT-only; cached V4 excluded',
        caveat='Library previously developed on FIT; not a pristine external test. Internal crossfit scores are selection-only.',public_auc=None)
    dump(path,report);return report
