"""Native supervised learners; explicit margins, GPU probes and ranking adapter."""
import json
import os
import subprocess
import threading
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from s6e11_v6.core import check_budget,dump,atomic_npz,hash_object,logodds
from s6e11_v6.lineage import splits
from .features import Designs

GPU_LOCKS={0:threading.Lock(),1:threading.Lock()}


def default_params(spec,smoke=False):
    p=dict(alpha=50,parent=2000,policy='fixed',C_ref=.3,normalized=spec['family']!='M0',knots=8 if smoke else 16,
           rare=5 if smoke else 100,l1_ratio=0.,transductive=False)
    if spec['name']=='M1_fixed_C':p['normalized']=False
    if spec['name']=='M1_transductive':p['transductive']=True
    if spec['family']=='M3':p.update(leaves=4,lr=.035,child=15 if smoke else 200,l2=10.,columns=.8,path_smooth=0.,extra=False)
    if spec['family'] in ['M5','M6']:p.update(depth=3,lr=.04,child=1. if smoke else 50.,l2=20.,columns=.8,subsample=.85,pairs=4)
    if spec['family']=='M4':p.update(depth=5,lr=.05,l2=30.,random=.3,ctr=1)
    if spec['family']=='M7':p.update(interactions=0 if smoke else 8,leaves=2,lr=.025)
    return p


def suggest(trial,spec,cfg):
    p=default_params(spec,cfg['smoke']);f=spec['family']
    if cfg['smoke']:return p
    if f in ['M0','M1']:
        p.update(alpha=trial.suggest_categorical('alpha',[5,50,200]),policy=trial.suggest_categorical('policy',['fixed','scaled']),
                 C_ref=trial.suggest_categorical('C_ref',[.03,.3,3.]))
        if f=='M1':p['parent']=trial.suggest_categorical('parent',[200,2000])
    if f=='M2':
        p.update(knots=trial.suggest_categorical('knots',[8,16,32]),rare=trial.suggest_categorical('rare',[20,100,500]),
                 C_ref=trial.suggest_categorical('C_ref',[.03,.3,3.]),l1_ratio=trial.suggest_categorical('l1_ratio',[0.,.1]))
    if f=='M3':
        p.update(leaves=trial.suggest_categorical('leaves',[4,8,16,32]),lr=trial.suggest_float('lr',.01,.06,log=True),
            child=trial.suggest_int('child',100,1500,log=True),l2=trial.suggest_float('l2',1.,100.,log=True),
            columns=trial.suggest_float('columns',.6,1.),path_smooth=trial.suggest_categorical('path_smooth',[0.,10.,50.]),
            extra=trial.suggest_categorical('extra',[False,True]))
    if f in ['M5','M6']:
        p.update(depth=trial.suggest_int('depth',2,4 if f=='M6' else 5),lr=trial.suggest_float('lr',.015,.07,log=True),
            child=trial.suggest_float('child',20.,300.,log=True),l2=trial.suggest_float('l2',3.,100.,log=True),
            columns=trial.suggest_float('columns',.6,1.),subsample=trial.suggest_float('subsample',.7,1.))
        if f=='M6':p['pairs']=trial.suggest_categorical('pairs',[1,4,8])
    if f=='M4':p.update(depth=trial.suggest_int('depth',4,7),lr=trial.suggest_float('lr',.02,.08,log=True),
        l2=trial.suggest_float('l2',10.,100.,log=True),random=trial.suggest_float('random',.01,3.,log=True))
    if f=='M7':p.update(interactions=trial.suggest_categorical('interactions',[0,8,16]),leaves=trial.suggest_categorical('leaves',[2,3]))
    return p


def probe_hardware(out,mode='AUTO'):
    """Probe model CUDA support, without a Torch dependency or silent mid-run fallback."""
    path=Path(out)/'hardware.json'
    saved=json.loads(path.read_text()) if path.exists() else None
    if saved is not None:assert saved['requested']==mode,'Keep hardware mode on resume or start a new run'
    report=dict(requested=mode,xgb='cpu',cat='cpu',cards=[],errors=[])
    try:
        r=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total,driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
        if r.returncode==0:report['cards']=r.stdout.strip().splitlines()
    except (FileNotFoundError,subprocess.TimeoutExpired):pass
    rng=np.random.default_rng(7);x=rng.normal(size=(80,5));y=np.arange(80)%2
    if mode!='CPU' and report['cards']:
        try:
            from xgboost import XGBClassifier
            m=XGBClassifier(n_estimators=2,max_depth=2,tree_method='hist',device='cuda:0',n_jobs=1).fit(x,y)
            device=json.loads(m.get_booster().save_config())['learner']['generic_param']['device']
            assert device.startswith('cuda'),device;report['xgb']='cuda:0'
        except Exception as e:report['errors'].append(dict(family='xgb',error=repr(e)))
        try:
            from catboost import CatBoostClassifier
            ordinal=1 if len(report['cards'])>1 else 0
            CatBoostClassifier(iterations=2,depth=2,task_type='GPU',devices=str(ordinal),verbose=False,allow_writing_files=False).fit(x,y)
            report['cat']='cuda:'+str(ordinal)
        except Exception as e:report['errors'].append(dict(family='cat',error=repr(e)))
    if mode=='GPU' and (report['xgb']=='cpu' or report['cat']=='cpu'):
        dump(path.with_name('hardware_probe_failed.json'),report);raise RuntimeError('Requested GPU but learner GPU probe failed; inspect hardware_probe_failed.json or use a new CPU run')
    report['gpu_retrain_bitwise_deterministic']=False
    if saved is not None:
        assert (saved['xgb'],saved['cat'])==(report['xgb'],report['cat']),'Resume learner CPU/GPU backends no longer match'
        return saved
    dump(path,report);return report


def normalized_C(C_ref,n,reference_n,normalize=True):
    return C_ref*reference_n/n if normalize else C_ref


def logistic(x,y,p,cfg,reference_n):
    C=normalized_C(p['C_ref'],len(y),reference_n,p.get('normalized',True));is_sparse=hasattr(x,'tocsr')
    kwargs=dict(C=C,solver='lbfgs' if is_sparse else 'newton-cholesky',max_iter=cfg['sparse_iter'] if is_sparse else cfg['glm_iter'],
                tol=1e-6 if is_sparse else 1e-8,random_state=cfg['seed'])
    if p.get('l1_ratio',0)>0:kwargs.update(solver='saga',penalty='elasticnet',l1_ratio=p['l1_ratio'])
    with threadpool_limits(cfg['threads']):model=LogisticRegression(**kwargs).fit(x,y)
    if model.n_iter_.max()>=kwargs['max_iter'] and kwargs['solver']=='newton-cholesky':
        retry={**kwargs,'solver':'lbfgs','max_iter':max(3000,kwargs['max_iter']),'tol':1e-7}
        with threadpool_limits(cfg['threads']):model=LogisticRegression(**retry).fit(x,y)
        model.long_solver_retry_='Newton reached cap; converged same-C L-BFGS fallback'
        kwargs=retry
    if model.n_iter_.max()>=kwargs['max_iter']:raise RuntimeError('Logistic convergence cap reached; this trial is not a converged model')
    return model


def sample(y,spec,seed,teacher):
    q=np.full(len(y),spec['keep']);q[y==1]=1.
    if spec['name']=='M3_random_matched_ipw':
        threshold=np.quantile(teacher[y==0],.9);fraction=np.mean(teacher[y==0]>=threshold)
        q[y==0]=fraction+(1-fraction)*.2
    if spec['hard']:
        threshold=np.quantile(teacher[y==0],.9);q[(y==0)&(teacher>=threshold)]=1.
    ix=np.flatnonzero(np.random.default_rng(seed).random(len(y))<q)
    weight=(1/q[ix] if spec['ipw'] else np.ones(len(ix)));weight[y[ix]==1]*=spec['weight']
    assert np.all(np.isin(np.flatnonzero(y==1),ix)) and np.any(y[ix]==0)
    shift=0. if spec['ipw'] else np.log(spec['weight'])-np.log(spec['keep'])
    assert not spec['hard'] or spec['ipw']
    return ix,weight,float(shift),dict(rows=len(ix),positive=int(y[ix].sum()),population_rows=len(y),
        training_sample_hash=hash_object(ix.tolist()),min_inclusion_probability=float(q.min()),ipw=spec['ipw'],logit_shift=float(shift),
        note='Hard proposal keeps top10% plus random easy negatives; row-budget matched control reported separately')


class Context:
    def __init__(self,bank,y,out,cfg,hardware,reference_n):
        self.bank,self.y,self.out,self.cfg,self.hw,self.reference_n=bank,y,Path(out),cfg,hardware,reference_n
        self.design=Designs(bank,y,out,cfg)
        self.materialize_lock=threading.RLock()

    def teacher(self,train,apply,seed,need_oof):
        signature=dict(train=hash_object(train.tolist()),apply=hash_object(apply.tolist()),seed=seed)
        folder=self.out/'teachers'/hash_object(signature);folder.mkdir(parents=True,exist_ok=True)
        path=folder/'prediction.npz'
        if not path.exists():
            spec=dict(view='legacy');p=dict(alpha=50,policy='fixed')
            a,b,design=self.design.get(train,apply,spec,p,seed)
            model=logistic(a,self.y[train],dict(C_ref=.3,normalized=False),self.cfg,len(train));za=model.decision_function(a);zb=model.decision_function(b)
            atomic_npz(path,train_margin=za,apply_margin=zb);joblib.dump(model,folder/'glm.joblib')
            dump(folder/'lineage.json',dict(**signature,design=str(design.relative_to(self.out)),scope='fixed legacy recipe, training partition only'))
        with np.load(path) as z:za=z['train_margin'];zb=z['apply_margin']
        zo=None
        if need_oof:
            root=folder/'crossfit';root.mkdir(exist_ok=True);zo=np.full(len(train),np.nan,np.float32);lineage=[]
            for k,(a,b) in enumerate(splits(train,self.y,self.bank.groups,self.cfg['margin_folds'],seed+41,False)):
                check_budget();cp=root/f'fold_{k}.npz'
                signature=dict(train=hash_object(train[a].tolist()),valid=hash_object(train[b].tolist()),smoothing=50,policy='fixed')
                if cp.exists():
                    with np.load(cp) as z:assert str(z['signature'])==hash_object(signature);pred=z['score']
                else:
                    x,v,_=self.design.get(train[a],train[b],dict(view='legacy'),dict(alpha=50,policy='fixed'),seed+41+k)
                    model=logistic(x,self.y[train[a]],dict(C_ref=.3,normalized=False),self.cfg,len(a));pred=model.decision_function(v).astype('float32')
                    atomic_npz(cp,score=pred,signature=np.array(hash_object(signature)));del x,v,model
                zo[b]=pred;lineage.append(signature)
            assert np.isfinite(zo).all()
            dump(root/'lineage.json',dict(folds=lineage,level='encoder and fixed-C teacher exclude held-out groups',
                caveat='conditional on frozen recipe; solver fallback preserves objective, convergence checked'))
        return za,zb,zo,folder

    def materialize(self,train,apply,spec,p,seed):
        a,b,design=self.design.get(train,apply,spec,p,seed)
        za=np.full(len(train),logodds(np.mean(self.y[train])));zb=np.full(len(apply),za[0]);zo=None;teacher=None
        if spec['residual']!='none' or spec['hard']:
            za,zb,zo,teacher=self.teacher(train,apply,seed,spec['residual']=='oof' or spec['hard'])
        return dict(a=a,b=b,za=za,zb=zb,zo=zo,design=design,teacher=teacher)

    def fit(self,train,apply,spec,p,seed,rounds,valid=False,bundle=None):
        check_budget()
        if bundle is None:
            with self.materialize_lock:bundle=self.materialize(train,apply,spec,p,seed)
        device=self.hw['cat' if spec['family']=='M4' else 'xgb'] if spec['family'] in ['M4','M5','M6'] else 'cpu'
        lock=GPU_LOCKS[int(device.split(':')[-1])] if device.startswith('cuda') else threading.Lock()
        with lock:return self._fit(train,apply,spec,p,seed,rounds,valid,bundle,device)

    def _fit(self,train,apply,spec,p,seed,rounds,valid,v,device):
        cfg=self.cfg;family=spec['family'];a,b=v['a'],v['b'];y=self.y[train];yv=self.y[apply] if valid else None
        if family in ['M0','M1','M2']:
            model=logistic(a,y,p,cfg,self.reference_n);score=model.decision_function(b)
            return model,np.array(score),1,dict(C_actual=model.C,train_rows=len(train),sampling=None)
        teacher=v['zo'] if v['zo'] is not None else v['za']
        ix,weights,shift,info=sample(y,spec,seed,teacher)
        za=(teacher if spec['residual']=='oof' else v['za'])+shift
        zb=v['zb']+shift
        if spec['residual']=='none':za=np.full(len(train),logodds(np.mean(y))+shift);zb=np.full(len(apply),za[0])
        if family=='M3':
            import lightgbm as lgb
            model=lgb.LGBMClassifier(n_estimators=rounds,num_leaves=p['leaves'],learning_rate=p['lr'],min_child_samples=p['child'],
                reg_lambda=p['l2'],colsample_bytree=p['columns'],path_smooth=p['path_smooth'],extra_trees=p['extra'],
                n_jobs=cfg['threads'],random_state=seed,verbosity=-1,metric='auc')
            kw=dict(init_score=za[ix],sample_weight=weights)
            if valid:kw.update(eval_set=[(b,yv)],eval_init_score=[zb],callbacks=[lgb.early_stopping(cfg['tree_patience'],verbose=False)])
            model.fit(a[ix],y[ix],**kw);count=model.best_iteration_ if valid else rounds
            score=zb+model.predict(b,raw_score=True)-shift
        elif family in ['M5','M6']:
            from xgboost import XGBClassifier,XGBRanker
            kw=dict(n_estimators=rounds,max_depth=p['depth'],learning_rate=p['lr'],min_child_weight=p['child'],reg_lambda=p['l2'],
                colsample_bytree=p['columns'],subsample=p['subsample'],tree_method='hist',device=device,n_jobs=cfg['threads'],
                random_state=seed,eval_metric='auc')
            if valid:kw['early_stopping_rounds']=cfg['tree_patience']
            args=dict(verbose=False)
            if family=='M6':
                assert spec['keep']==1 and spec['weight']==1
                # Ranking's built-in grouped AUC is not necessarily sklearn global ROC-AUC.
                # Explicit custom global metric + maximize callback selects the competition objective.
                from xgboost.callback import EarlyStopping
                kw['eval_metric']=roc_auc_score;kw.pop('early_stopping_rounds',None)
                if valid:kw['callbacks']=[EarlyStopping(rounds=cfg['tree_patience'],metric_name='roc_auc_score',data_name='validation_0',maximize=True,save_best=True)]
                model=XGBRanker(**kw,objective='rank:pairwise',lambdarank_pair_method='mean',lambdarank_num_pair_per_sample=p['pairs'])
                args['group']=[len(train)]
                if valid:args.update(eval_set=[(b,yv)],eval_group=[[len(apply)]])
                model.fit(a,y,**args);score=model.predict(b,output_margin=True)
            else:
                model=XGBClassifier(**kw,objective='binary:logistic')
                args.update(base_margin=za[ix],sample_weight=weights)
                if valid:args.update(eval_set=[(b,yv)],base_margin_eval_set=[zb])
                model.fit(a[ix],y[ix],**args);score=model.predict(b,output_margin=True,base_margin=zb)-shift
            count=model.best_iteration+1 if valid else rounds
        elif family=='M4':
            from catboost import CatBoostClassifier,Pool
            native=spec['view']=='native'
            xx=self.bank.native.iloc[train[ix]] if native else a[ix];vv=self.bank.native.iloc[apply] if native else b
            cats=self.bank.native_columns if native else None
            kw=dict(iterations=rounds,depth=p['depth'],learning_rate=p['lr'],l2_leaf_reg=p['l2'],random_strength=p['random'],
                border_count=128,max_ctr_complexity=p['ctr'],thread_count=cfg['threads'],random_seed=seed,loss_function='Logloss',
                eval_metric='AUC',verbose=False,allow_writing_files=False)
            if device.startswith('cuda'):kw.update(task_type='GPU',devices=device.split(':')[-1],boosting_type='Plain')
            model=CatBoostClassifier(**kw);tr=Pool(xx,y[ix],cat_features=cats,baseline=za[ix],weight=weights)
            args={}
            if valid:args.update(eval_set=Pool(vv,yv,cat_features=cats,baseline=zb),use_best_model=True,early_stopping_rounds=cfg['tree_patience'])
            model.fit(tr,**args);count=model.tree_count_;score=zb+model.predict(vv,prediction_type='RawFormulaVal')-shift
        else:
            from interpret.glassbox import ExplainableBoostingClassifier
            interactions=p['interactions'];pairs=[]
            if interactions:
                from interpret.utils import measure_interactions
                size=min(20000,len(y));indices=np.random.default_rng(seed).choice(len(y),size,replace=False)
                measured=measure_interactions(a[indices],y[indices],init_score=teacher[indices])
                pairs=[item[0] for item in measured[:interactions]]
            model=ExplainableBoostingClassifier(interactions=pairs,learning_rate=p['lr'],max_rounds=rounds,
                max_bins=64 if cfg['smoke'] else 256,max_interaction_bins=16 if cfg['smoke'] else 32,
                max_leaves=p['leaves'],outer_bags=cfg['ebm_bags'],n_jobs=cfg['threads'],random_state=seed,
                validation_size=.15,early_stopping_rounds=5 if cfg['smoke'] else 100)
            model.fit(a,y,init_score=teacher);score=model.decision_function(b,init_score=v['zb'])
            count=rounds;info.update(internal_stopping_metric='log_loss',interactions=[list(k) for k in pairs])
        assert np.isfinite(score).all();return model,np.array(score),int(count),info
