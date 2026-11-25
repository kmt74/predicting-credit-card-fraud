"""Controlled imbalance/native-category experiments; shortlist before full training."""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss,brier_score_loss

from .core import atomic_npz,check_budget,dump,hash_object,logodds
from .trees import fit,predict,params


def recipes():
    base=dict(family='lightgbm',native=False,raw_numeric=False,residual=True,offset='oof',positive_weight=1.,
              negative_keep=1.,ipw=False,hard=False)
    def make(name,**kw):return {**base,**kw,'name':name}
    return [make('lgb_oof'),make('lgb_in_sample',offset='in_sample'),
            make('cat_native',family='catboost',native=True,residual=False),
            make('cat_encoded',family='catboost',residual=False),
            make('lgb_raw',raw_numeric=True,residual=False),
            make('lgb_weight2',positive_weight=2.),make('lgb_weight5',positive_weight=5.),
            make('lgb_neg50',negative_keep=.5),make('lgb_neg25',negative_keep=.25),
            make('lgb_neg25_ipw',negative_keep=.25,ipw=True),
            make('lgb_hard_ipw',negative_keep=.2,ipw=True,hard=True),
            make('lgb_standalone',residual=False),make('xgb_oof',family='xgboost')]


def fixed_params(spec):
    if spec['family']=='lightgbm':return dict(num_leaves=4,learning_rate=.04,min_child_samples=200,reg_lambda=10.,colsample_bytree=.8,max_bin=255)
    if spec['family']=='xgboost':return dict(max_depth=3,learning_rate=.04,min_child_weight=50.,reg_lambda=20.,colsample_bytree=.8,subsample=.85)
    return dict(depth=5,learning_rate=.05,l2_leaf_reg=30.,random_strength=.3,border_count=128,max_ctr_complexity=1)


def sample_rows(y,spec,seed,teacher):
    """Only supplied training labels/OOF teacher affect selection; all positives retained."""
    q=np.full(len(y),spec['negative_keep'],dtype=float);q[y==1]=1.
    if spec['hard']:
        # Teacher must be genuinely crossfit inside this training partition.
        threshold=np.quantile(teacher[y==0],.9);q[(y==0)&(teacher>=threshold)]=1.
    chosen=np.flatnonzero(np.random.default_rng(seed).random(len(y))<q)
    assert set(np.flatnonzero(y==1))<=set(chosen) and np.any(y[chosen]==0)
    weights=np.ones(len(chosen),dtype=float)
    if spec['ipw']:weights/=q[chosen]
    weights[y[chosen]==1]*=spec['positive_weight']
    shift=0. if spec['ipw'] else np.log(spec['positive_weight'])-np.log(spec['negative_keep'])
    # No class-only prior formula for X-dependent hard mining.
    assert not spec['hard'] or spec['ipw']
    return chosen,weights,float(shift),dict(rows=len(chosen),positive=int(y[chosen].sum()),
        eligible_rows=len(y),selected_hash=hash_object(chosen.tolist()),
        objective='population-IPW' if spec['ipw'] else 'class-shifted ranking',
        score_correction='subtract known class-only log prior shift; ideal-distribution convention, not calibration proof',shift=shift)


def metrics(y,score):
    p=expit(score)
    return dict(auc=float(roc_auc_score(y,score)),ap=float(average_precision_score(y,score)),
                logloss=float(log_loss(y,p,labels=[0,1])),brier=float(brier_score_loss(y,p)))


def merit(y,p,reference):
    # Only INNER labels; retain weaker standalone models when they help a GLM blend.
    results=[(float(roc_auc_score(y,(1-w)*reference+w*p)),w) for w in [0.,.1,.25,.5,1.]]
    best=max(results)
    return dict(inner_blend_auc=best[0],inner_blend_weight=best[1])


def train_bags(spec,parameters,a,b,cfg,rounds,seed,valid=True,raw=None,cats=None):
    result=[];used=[];sampling=[]
    number=cfg['sampling_bags'] if spec['negative_keep']<1 else 1
    baseline=float(logodds(np.mean(a['y'])))
    for bag in range(number):
        check_budget()
        requires_oof=spec['hard'] or (not spec['native'] and spec['residual'] and spec['offset']=='oof')
        assert 'offset_oof' in a or not requires_oof
        ix,weight,shift,info=sample_rows(a['y'],spec,seed+bag*7919,a.get('offset_oof',a['offset']))
        if spec['native']:
            from catboost import CatBoostClassifier,Pool
            model=CatBoostClassifier(**parameters,iterations=rounds,loss_function='Logloss',eval_metric='AUC',
                random_seed=seed+bag,thread_count=cfg['threads'],verbose=False,allow_writing_files=False)
            tr=Pool(raw.iloc[a['ids'][ix]],a['y'][ix],cat_features=cats,weight=weight,
                    baseline=np.full(len(ix),baseline+shift))
            kw={}
            if valid:kw=dict(eval_set=Pool(raw.iloc[b['ids']],b['y'],cat_features=cats,
                                         baseline=np.full(len(b['ids']),baseline+shift)),
                             early_stopping_rounds=cfg['tree_patience'],use_best_model=True)
            model.fit(tr,**kw);count=model.tree_count_
            score=baseline+model.predict(raw.iloc[b['ids']],prediction_type='RawFormulaVal')
        else:
            z=a.get('offset_oof',a['offset']) if spec['offset']=='oof' else a['offset']
            za=z+shift if spec['residual'] else np.full(len(z),baseline+shift,dtype=np.float32)
            zb=b['offset']+shift if spec['residual'] else np.full(len(b['ids']),baseline+shift,dtype=np.float32)
            key='x_raw' if spec.get('raw_numeric') else 'x'
            model,count=fit(spec['family'],parameters,a[key][ix],a['y'][ix],za[ix],cfg,seed+bag,rounds,
                valid=(b[key],b['y'],zb) if valid else None,sample_weight=weight)
            score=predict(spec['family'],model,b[key],zb)-shift
        result.append(score);used.append(int(count));sampling.append(info)
        if not valid:yield model,np.array(score),int(count),info
    if valid:yield None,np.mean(result,axis=0),int(np.median(used)),sampling


def read(path):
    with np.load(path) as d:return {k:d[k] for k in d.files}


def screen(out,cfg):
    out=Path(out);root=out/'research';root.mkdir(exist_ok=True)
    path=root/'screen.json';records=json.loads(path.read_text()) if path.exists() else []
    a,b=read(out/'design/inner_train.npz'),read(out/'design/inner_valid.npz')
    raw=joblib.load(out/'native.joblib',mmap_mode='r');cats=json.loads((out/'native_columns.json').read_text())
    for spec in recipes():
        if any(r['name']==spec['name'] for r in records):continue
        check_budget()
        elapsed=sum(r['seconds'] for r in records)
        if elapsed>=cfg['screen_seconds'] and len(records)>=3:break
        begin=time.monotonic()
        _,score,count,sampling=next(train_bags(spec,fixed_params(spec),a,b,cfg,cfg['screen_rounds'],cfg['seed'],True,raw,cats))
        rec=dict(name=spec['name'],spec=spec,params=fixed_params(spec),rounds=count,**metrics(b['y'],score),
                 **merit(b['y'],score,b['offset']),seconds=time.monotonic()-begin,sampling=sampling)
        atomic_npz(root/f"screen_{spec['name']}.npz",score=score,ids=b['ids'])
        records.append(rec);dump(path,records);print('SCREEN',spec['name'],rec['auc'],rec['inner_blend_auc'],flush=True)
    if not (root/'shortlist.json').exists():
        # One member per estimator/view family; no swarm of near-identical weighted LGBs.
        ranked=sorted(records,key=lambda r:(r['inner_blend_auc'],r['auc']),reverse=True)
        chosen=[];seen=set()
        for r in ranked:
            family='native_cat' if r['spec']['native'] else r['spec']['family']
            if family in seen:continue
            chosen.append(r);seen.add(family)
            if len(chosen)>=cfg['shortlist']:break
        dump(root/'shortlist.json',dict(candidates=chosen,selection='INNER only; solo and marginal GLM gain',
             screened=[r['name'] for r in records],not_screened=[r['name'] for r in recipes() if r['name'] not in {s['name'] for s in records}],
             deferred=['SMOTENC/focal: no evidence to justify before weight/sampling controls',
                       'EBM: prior no-gain pilot, no new view hypothesis',
                       'neural/foundation/LLM: not in this revision main pipeline']))
    return json.loads((root/'shortlist.json').read_text())['candidates']


def search_params(out,record,a,b,cfg,raw,cats,trials=None):
    root=Path(out);root.mkdir(parents=True,exist_ok=True);target=root/'chosen.json'
    if target.exists():return json.loads(target.read_text())
    spec=record['spec'];storage=optuna.storages.RDBStorage('sqlite:///'+str((root/'study.db').resolve()).replace('\\','/'))
    study=optuna.create_study(study_name=spec['name'],direction='maximize',storage=storage,
        sampler=optuna.samplers.TPESampler(seed=cfg['seed']),load_if_exists=True)
    for t in study.trials:
        if t.state==optuna.trial.TrialState.RUNNING:study.tell(t.number,state=optuna.trial.TrialState.FAIL)
    if not study.trials:study.enqueue_trial(fixed_params(spec))
    cap=trials if trials is not None else cfg['search_trials']
    while len([t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE])<cap:
        check_budget()
        if sum(t.user_attrs.get('seconds',0.) for t in study.trials)>=cfg['search_seconds'] and study.best_trials:break
        t=study.ask();parameters=params(t,spec['family'])
        if spec['family']=='catboost':parameters['max_ctr_complexity']=1
        start=time.monotonic()
        _,score,count,sampling=next(train_bags(spec,parameters,a,b,cfg,cfg['tree_rounds'],cfg['seed'],True,raw,cats))
        t.set_user_attr('rounds',count);t.set_user_attr('seconds',time.monotonic()-start)
        value=float(roc_auc_score(b['y'],score))
        t.set_user_attr('sampling',sampling)
        if not study.best_trials or value>study.best_value:
            atomic_npz(root/'inner_prediction.npz',score=score,ids=b['ids'])
        study.tell(t,value)
    t=study.best_trial;parameters=dict(t.params)
    if spec['family']=='xgboost':parameters['subsample']=.85
    if spec['family']=='catboost':parameters.update(border_count=128,max_ctr_complexity=1)
    chosen=dict(spec=spec,params=parameters,rounds=t.user_attrs['rounds'],inner_auc=t.value,
                completed_trials=len([r for r in study.trials if r.state==optuna.trial.TrialState.COMPLETE]))
    dump(target,chosen);storage.remove_session();storage.engine.dispose();return chosen


def tune(out,cfg):
    out=Path(out);records=screen(out,cfg);a,b=read(out/'design/inner_train.npz'),read(out/'design/inner_valid.npz')
    raw=joblib.load(out/'native.joblib',mmap_mode='r');cats=json.loads((out/'native_columns.json').read_text())
    return [search_params(out/'candidates'/r['name'],r,a,b,cfg,raw,cats) for r in records]


def refit(out,candidates,cfg):
    out=Path(out);raw=joblib.load(out/'native.joblib',mmap_mode='r');cats=json.loads((out/'native_columns.json').read_text())
    lineage=json.loads((out/'prediction_lineage.json').read_text())['components'] if (out/'prediction_lineage.json').exists() else []
    for chosen in candidates:
        spec=chosen['spec'];root=out/'candidates'/spec['name']
        for stage,roles in [('fit',['select','audit']),('full',['test'])]:
            target=root/f'{stage}_predictions.npz'
            if target.exists():continue
            a=read(out/f'design/{stage}_train.npz');apps=[read(out/f'design/{stage}_{r}.npz') for r in roles]
            b={k:np.concatenate([v[k] for v in apps]) for k in apps[0]}
            pred=[]
            for seed in cfg['bags']:
                path=root/f'{stage}_seed{seed}.npz'
                if not path.exists():
                    samples=[]
                    for j,(model,score,_,sampling) in enumerate(train_bags(spec,chosen['params'],a,b,cfg,chosen['rounds'],seed,False,raw,cats)):
                        samples.append(score)
                        if stage=='full':
                            joblib.dump(model,root/f'model_seed{seed}_bag{j}.joblib')
                            dump(root/f'model_seed{seed}_bag{j}_metadata.json',dict(spec=spec,
                                 population_prior_logit=float(logodds(np.mean(a['y']))),sampling=sampling,
                                 inference='Native Cat adds prior logit; encoded models use full GLM margin or prior and objective-shift convention'))
                    atomic_npz(path,score=np.mean(samples,axis=0),ids=b['ids'])
                pred.append(read(path)['score'])
            atomic_npz(target,score=np.mean(pred,axis=0),ids=b['ids'])
            lineage.append(dict(name=spec['name'],stage=stage,training_ids_hash=hash_object(a['ids'].tolist()),
                 prediction_ids_hash=hash_object(b['ids'].tolist()),train_rows=len(a['ids']),
                 learned_transforms='stage train only; OOF GLM margin unless in-sample control selected'))
    unique={(r['name'],r['stage']):r for r in lineage}
    dump(out/'prediction_lineage.json',dict(components=list(unique.values()),historical_anchor='only original held-out roles; never reused as new confirmation OOF'))
