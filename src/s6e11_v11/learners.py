import gc,json,os,threading,time,warnings
from collections import OrderedDict
from pathlib import Path
import joblib
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .core import check,Paused,dump,load,npz,read,sha,signature,splits,logodds
from .trace import event

GPU_LOCKS={0:threading.RLock(),1:threading.RLock()}


def logistic(x,y,C,cfg):
    for solver,limit in [('newton-cholesky',cfg['glm_max_iter']),('lbfgs',max(3000,cfg['glm_max_iter']))]:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter('always',ConvergenceWarning)
            model=LogisticRegression(C=C,solver=solver,max_iter=limit,tol=1e-7)
            with threadpool_limits(cfg['threads']):model.fit(x,y)
        if int(model.n_iter_.max())<limit:return model
    raise RuntimeError('GLM did not converge; refusing an unchecked teacher/model')


def parameters(spec,cfg,trial=0):
    p=dict(C=spec['C'],leaves=4,depth=6 if spec['view']=='native' else 3,lr=.035,child=200.,l2=20.,columns=.9,
        width=32 if cfg['smoke'] else 256,dropout=.1,embedding=4 if cfg['smoke'] else 8,members=2 if cfg['smoke'] else 16,
        blocks=1 if cfg['smoke'] else 2,weight_decay=.01,nn_lr=.0008)
    if cfg['smoke']:p['child']=10.
    if trial:
        rng=np.random.default_rng(cfg['seed']+trial*71+sum(map(ord,spec['name'])))
        p.update(C=float(rng.choice([.03,.1,.3,1.])),leaves=int(rng.choice([4,8,16])),depth=int(rng.choice([2,3,4])),
            lr=float(rng.choice([.02,.035,.06])),child=float(rng.choice([100,300,800])),l2=float(rng.choice([5,20,80])),
            columns=float(rng.choice([.7,.9,1.])),nn_lr=float(rng.choice([.0003,.0008,.0015])),dropout=float(rng.choice([.05,.15,.25])))
        if spec['view']=='native':p['depth']=int(rng.choice([4,5,6,7]))
    return p


def hardware(cfg):
    report=dict(requested=cfg['hardware'],xgb='cpu',cat='cpu',tabm='cpu',errors=[])
    if cfg['hardware']=='CPU' or cfg['smoke']:return report
    try:
        import torch
        count=torch.cuda.device_count()
        if count:
            x=np.random.default_rng(7).normal(size=(128,4));y=np.arange(128)%3==0
            from xgboost import XGBClassifier
            XGBClassifier(n_estimators=2,max_depth=2,tree_method='hist',device='cuda:0').fit(x,y)
            report['xgb']='cuda:0';report['tabm']='cuda:0'
            from catboost import CatBoostClassifier
            device=1 if count>1 else 0
            CatBoostClassifier(iterations=2,depth=2,task_type='GPU',devices=str(device),verbose=False,allow_writing_files=False).fit(x,y)
            report['cat']='cuda:'+str(device)
        else:report['errors'].append('No CUDA GPU visible')
    except Exception as e:report['errors'].append(repr(e))
    if cfg['hardware']=='GPU' and any(report[k]=='cpu' for k in ['xgb','cat','tabm']):raise RuntimeError('Required GPU probe failed: '+str(report))
    return report


class Context:
    def __init__(self,bank,y,groups,cfg,hw):
        self.bank,self.y,self.groups,self.cfg,self.hw=bank,y,groups,cfg,hw
        self.out=Path(cfg['out']);self.lock=threading.RLock();self.cache=OrderedDict()
    def design(self,train,apply,spec,seed):
        key=signature(dict(train=train.tolist(),apply=apply.tolist(),view=spec['view'],smooth=spec['smooth'],counts=spec['counts'],seed=seed))
        with self.lock:
            if key not in self.cache:
                self.cache[key]=self.bank.design(train,apply,self.y,self.groups,spec,seed)
                while len(self.cache)>1:self.cache.popitem(last=False)
            return self.cache[key]
    def release(self):
        with self.lock:self.cache.clear()
        gc.collect()
    def teacher(self,train,apply,seed,view='rich'):
        assert view in ['exact','rich']
        key=signature(dict(train=train.tolist(),apply=apply.tolist(),seed=seed,view=view))
        folder=self.out/'teachers'/key;path=folder/'margins.npz';marker=folder/'done.json'
        # Materialization serialized: teacher inner encoders never race or duplicate on disk.
        with self.lock:
            if marker.exists():
                assert sha(path)==load(marker)['sha256'];d=read(path);return d['train_margin'],d['apply_margin']
            check(self.cfg);train_margin=np.full(len(train),np.nan);spec=dict(view=view,smooth=50,counts=view!='exact')
            for k,(a,b) in enumerate(splits(train,self.y,self.groups,self.cfg['margin_folds'],seed+59)):
                check(self.cfg);x,v=self.bank.design(train[a],train[b],self.y,self.groups,spec,seed+100+k)
                scaler=StandardScaler().fit(x);model=logistic(scaler.transform(x),self.y[train[a]],.3,self.cfg)
                train_margin[b]=model.decision_function(scaler.transform(v));del x,v,model,scaler
            x,v=self.bank.design(train,apply,self.y,self.groups,spec,seed+1000)
            scaler=StandardScaler().fit(x);model=logistic(scaler.transform(x),self.y[train],.3,self.cfg)
            valid=model.decision_function(scaler.transform(v));assert np.isfinite(train_margin).all()
            npz(path,train_margin=train_margin,apply_margin=valid)
            dump(marker,dict(sha256=sha(path),train=signature(train.tolist()),apply=signature(apply.tolist()),teacher_view=view,
                scope='Teacher GLM and encoders refitted within training-side crossfit. Apply labels never read.'))
            return train_margin,valid

    def fit(self,train,apply,spec,p,seed,maximum,valid=False,folder=None):
        check(self.cfg);family=spec['family'];device=self.hw.get(family,'cpu')
        if family=='rank':device=self.hw['xgb']
        lock=GPU_LOCKS[int(device.split(':')[-1])] if device.startswith('cuda') else threading.RLock()
        # Cache is bounded and arrays are RAM-only. Materialization finishes before model fit.
        if family=='nb':
            score=self.bank.naive_bayes(train,apply,self.y,spec['smooth'])
            return dict(kind='empirical_class_conditional',train_ids=train,smooth=spec['smooth']),score,1,dict(backend='cpu')
        if family=='sparse':a,b,transform=self.bank.sparse_design(train,apply)
        else:a,b=self.design(train,apply,spec,seed)
        if spec['residual']:offset,base=self.teacher(train,apply,seed,spec['teacher_view'])
        else:offset=np.zeros(len(train));base=np.zeros(len(apply))
        with lock:
            start=time.monotonic();event('FIT_START',model=spec['name'],train_rows=len(train),apply_rows=len(apply),seed=seed,backend=device,validation=valid)
            yy=self.y[train];yv=self.y[apply] if valid else None
            if family=='sparse':
                with warnings.catch_warnings(record=True):
                    with threadpool_limits(self.cfg['threads']):
                        model=LogisticRegression(C=p['C'],solver='lbfgs',max_iter=self.cfg['spline_max_iter'],tol=1e-6).fit(a,yy)
                if int(model.n_iter_.max())>=self.cfg['spline_max_iter']:raise RuntimeError('Sparse additive model failed convergence')
                score=model.decision_function(b);model=dict(model=model,transform=transform);count=1
            elif family=='glm':
                scaler=StandardScaler().fit(a);model=logistic(scaler.transform(a),yy,p['C'],self.cfg)
                score=model.decision_function(scaler.transform(b));model=dict(model=model,scaler=scaler);count=1
            elif family=='lgb':
                import lightgbm as lgb
                model=lgb.LGBMClassifier(n_estimators=maximum,num_leaves=p['leaves'],learning_rate=p['lr'],min_child_samples=int(p['child']),
                    reg_lambda=p['l2'],colsample_bytree=p['columns'],random_state=seed,n_jobs=self.cfg['threads'],verbosity=-1,metric='auc')
                kw={}
                if spec['residual']:kw['init_score']=offset
                if valid:
                    kw.update(eval_set=[(b,yv)],callbacks=[lgb.early_stopping(self.cfg['patience'],verbose=False)])
                    if spec['residual']:kw['eval_init_score']=[base]
                model.fit(a,yy,**kw);count=int(model.best_iteration_ or maximum)
                score=model.predict(b,raw_score=True)+(base if spec['residual'] else 0)
            elif family in ['xgb','rank']:
                from xgboost import XGBClassifier,XGBRanker
                kw=dict(n_estimators=maximum,max_depth=min(p['depth'],4),learning_rate=p['lr'],min_child_weight=p['child']/10,
                    reg_lambda=p['l2'],colsample_bytree=p['columns'],subsample=.9,tree_method='hist',device=device,
                    random_state=seed,n_jobs=self.cfg['threads'],eval_metric='auc')
                args=dict(verbose=False)
                if family=='rank':
                    from xgboost.callback import EarlyStopping
                    kw['eval_metric']=roc_auc_score
                    if valid:kw['callbacks']=[EarlyStopping(rounds=self.cfg['patience'],metric_name='roc_auc_score',data_name='validation_0',maximize=True,save_best=True)]
                    model=XGBRanker(**kw,objective='rank:pairwise',lambdarank_pair_method='mean',lambdarank_num_pair_per_sample=4)
                    args['group']=[len(train)]
                    if valid:args.update(eval_set=[(b,yv)],eval_group=[[len(apply)]])
                else:
                    if valid:kw['early_stopping_rounds']=self.cfg['patience']
                    model=XGBClassifier(**kw,objective='binary:logistic')
                    if spec['residual']:args['base_margin']=offset
                    if valid:
                        args['eval_set']=[(b,yv)]
                        if spec['residual']:args['base_margin_eval_set']=[base]
                model.fit(a,yy,**args)
                prediction=dict(output_margin=True)
                if spec['residual']:prediction['base_margin']=base
                score=model.predict(b,**prediction);count=int(model.best_iteration+1) if valid else maximum
            elif family=='cat':
                from catboost import CatBoostClassifier,Pool
                native=spec['view']=='native';x=self.bank.native.iloc[train] if native else a;v=self.bank.native.iloc[apply] if native else b
                cats=self.bank.native_cats if native else None
                kw=dict(iterations=maximum,depth=p['depth'],learning_rate=p['lr'],l2_leaf_reg=p['l2'],
                    random_seed=seed,thread_count=self.cfg['threads'],loss_function='Logloss',eval_metric='AUC',
                    max_ctr_complexity=1,border_count=128,verbose=False,allow_writing_files=False)
                if device.startswith('cuda'):kw.update(task_type='GPU',devices=device.split(':')[-1],boosting_type='Plain')
                model=CatBoostClassifier(**kw);args={}
                if valid:args.update(eval_set=Pool(v,yv,cat_features=cats),use_best_model=True,early_stopping_rounds=self.cfg['patience'])
                model.fit(Pool(x,yy,cat_features=cats),**args);score=model.predict(v,prediction_type='RawFormulaVal');count=model.tree_count_
            elif family=='tabm':
                from .neural import train as train_neural
                scaler=StandardScaler().fit(a);aa=scaler.transform(a).astype(np.float32);bb=scaler.transform(b).astype(np.float32)
                model,score,count=train_neural(aa,yy,bb,yv,p,seed,maximum,self.cfg,folder,device)
                model=dict(model=model,scaler=scaler)
            else:raise ValueError(family)
            assert np.isfinite(score).all() and len(score)==len(apply)
            info=dict(backend=device,fit_seconds=time.monotonic()-start,train_rows=len(train),residual=spec['residual'],teacher_view=spec.get('teacher_view'),
                offset_in_prediction=bool(spec['residual']),validation_labels_used=bool(valid))
            event('FIT_COMPLETE',model=spec['name'],rounds=count,**info)
            return model,np.asarray(score,dtype=float),int(count),info
