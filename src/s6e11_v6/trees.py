import json
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
from sklearn.metrics import roc_auc_score

from .core import atomic_npz,check_budget,dump


def predict(family,model,x,offset):
    if family=='lightgbm':return offset+model.predict(x,raw_score=True)
    if family=='catboost':return offset+model.predict(x,prediction_type='RawFormulaVal')
    # XGBoost already includes the supplied margin.
    return model.predict(x,output_margin=True,base_margin=offset)


def fit(family,params,x,y,z,cfg,seed,rounds,valid=None,sample_weight=None):
    if family=='lightgbm':
        import lightgbm as lgb
        model=lgb.LGBMClassifier(**params,n_estimators=rounds,n_jobs=cfg['threads'],random_state=seed,verbosity=-1,metric='auc')
        kw=dict(init_score=z,sample_weight=sample_weight)
        if valid is not None:
            v,yy,zz=valid;kw.update(eval_set=[(v,yy)],eval_init_score=[zz],eval_metric='auc',
                                  callbacks=[lgb.early_stopping(cfg['tree_patience'],verbose=False)])
        model.fit(x,y,**kw);count=model.best_iteration_ if valid is not None else rounds
    elif family=='xgboost':
        from xgboost import XGBClassifier
        kw={} if valid is None else dict(early_stopping_rounds=cfg['tree_patience'])
        model=XGBClassifier(**params,**kw,n_estimators=rounds,n_jobs=cfg['threads'],random_state=seed,
                            tree_method='hist',eval_metric='auc')
        kw=dict(base_margin=z,sample_weight=sample_weight)
        if valid is not None:
            v,yy,zz=valid;kw.update(eval_set=[(v,yy)],base_margin_eval_set=[zz],verbose=False)
        model.fit(x,y,**kw);count=model.best_iteration+1 if valid is not None else rounds
    else:
        from catboost import CatBoostClassifier,Pool
        model=CatBoostClassifier(**params,iterations=rounds,thread_count=cfg['threads'],random_seed=seed,
             loss_function='Logloss',eval_metric='AUC',verbose=False,allow_writing_files=False)
        kw={}
        if valid is not None:
            v,yy,zz=valid;kw=dict(eval_set=Pool(v,yy,baseline=zz),use_best_model=True,
                                 early_stopping_rounds=cfg['tree_patience'])
        model.fit(Pool(x,y,baseline=z,weight=sample_weight),**kw);count=model.tree_count_
    return model,int(count)


def params(trial,family):
    if family=='lightgbm':
        return dict(num_leaves=trial.suggest_categorical('num_leaves',[4,8,16,32]),
                    learning_rate=trial.suggest_float('learning_rate',.015,.08,log=True),
                    min_child_samples=trial.suggest_int('min_child_samples',100,1500,log=True),
                    reg_lambda=trial.suggest_float('reg_lambda',1.,100.,log=True),
                    colsample_bytree=trial.suggest_float('colsample_bytree',.5,1.),
                    max_bin=trial.suggest_categorical('max_bin',[127,255,511]))
    if family=='xgboost':
        return dict(max_depth=trial.suggest_int('max_depth',2,6),
                    learning_rate=trial.suggest_float('learning_rate',.015,.08,log=True),
                    min_child_weight=trial.suggest_float('min_child_weight',20.,300.,log=True),
                    reg_lambda=trial.suggest_float('reg_lambda',1.,100.,log=True),
                    colsample_bytree=trial.suggest_float('colsample_bytree',.5,1.),subsample=.85)
    return dict(depth=trial.suggest_int('depth',3,7),learning_rate=trial.suggest_float('learning_rate',.015,.08,log=True),
                l2_leaf_reg=trial.suggest_float('l2_leaf_reg',3.,100.,log=True),
                random_strength=trial.suggest_float('random_strength',.01,3.,log=True),border_count=128)


def run(out,family,cfg):
    out=Path(out);root=out/family;root.mkdir(exist_ok=True)
    if not (root/'chosen.json').exists():
        a=np.load(out/'design/inner_train.npz');b=np.load(out/'design/inner_valid.npz')
        study=optuna.create_study(study_name=family,direction='maximize',
            storage='sqlite:///'+str((root/'study.db').resolve()).replace('\\','/'),
            sampler=optuna.samplers.TPESampler(seed=cfg['seed']),load_if_exists=True)
        for trial in study.trials:
            if trial.state==optuna.trial.TrialState.RUNNING:study.tell(trial.number,state=optuna.trial.TrialState.FAIL)
        if not study.trials and family=='lightgbm':
            study.enqueue_trial(dict(num_leaves=4,learning_rate=.03,min_child_samples=200,
                                     reg_lambda=10.,colsample_bytree=.8,max_bin=255))
        elapsed=sum(t.user_attrs.get('seconds',0) for t in study.trials)
        while len([t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE])<cfg['tree_trials']:
            check_budget()
            if elapsed>=cfg['tree_seconds'] and study.best_trials:break
            t=study.ask();p=params(t,family);start=time.monotonic()
            model,rounds=fit(family,p,a['x'],a['y'],a['offset'],cfg,cfg['seed'],cfg['tree_rounds'],
                             valid=(b['x'],b['y'],b['offset']))
            auc=float(roc_auc_score(b['y'],predict(family,model,b['x'],b['offset'])))
            seconds=time.monotonic()-start;t.set_user_attr('rounds',rounds);t.set_user_attr('seconds',seconds)
            study.tell(t,auc);elapsed+=seconds
        best=study.best_trial;p=dict(best.params)
        if family=='xgboost':p['subsample']=.85
        if family=='catboost':p['border_count']=128
        dump(root/'chosen.json',dict(params=p,rounds=best.user_attrs['rounds'],inner_auc=best.value))
    chosen=json.loads((root/'chosen.json').read_text())
    for stage,roles in [('fit',['select','audit']),('full',['test'])]:
        if (root/f'{stage}_predictions.npz').exists():continue
        a=np.load(out/f'design/{stage}_train.npz');apps=[np.load(out/f'design/{stage}_{r}.npz') for r in roles]
        x=np.concatenate([d['x'] for d in apps]);offset=np.concatenate([d['offset'] for d in apps]);pred=[]
        for seed in cfg['bags']:
            check_budget();path=root/f'{stage}_b{seed}.npz'
            if not path.exists():
                model,_=fit(family,chosen['params'],a['x'],a['y'],a['offset'],cfg,seed,chosen['rounds'])
                score=predict(family,model,x,offset)
                if stage=='full':joblib.dump(model,root/f'model_b{seed}.joblib')
                atomic_npz(path,score=score)
            pred.append(np.load(path)['score'])
        atomic_npz(root/f'{stage}_predictions.npz',score=np.mean(pred,axis=0),ids=np.concatenate([d['ids'] for d in apps]))
    dump(root/'status.json',dict(status='COMPLETE'))
