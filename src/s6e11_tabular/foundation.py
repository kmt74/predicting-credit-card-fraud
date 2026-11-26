"""Local TabICLv2/TabH2O inference. No prediction service or language-model weights."""
import gc,math
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit,logit
from .common import check,dump,load,save_npz,read_npz,signature,sha


def context_indices(train,y,n,seed,policy='all_positive'):
    train=np.asarray(train);rng=np.random.default_rng(seed);n=min(n,len(train))
    pos=train[y[train]==1];neg=train[y[train]==0]
    if policy=='all_positive':
        if len(pos)>=n and n<len(train):raise ValueError(f'{len(pos)} fraud rows do not fit context {n}; raise context size')
        ix=np.r_[pos,rng.choice(neg,n-len(pos),replace=False)]
    elif policy=='natural':
        count=min(len(pos),max(1,int(round(n*len(pos)/len(train)))))
        ix=np.r_[rng.choice(pos,count,replace=False),rng.choice(neg,n-count,replace=False)]
    else:raise ValueError(policy)
    rng.shuffle(ix);assert len(np.unique(ix))==len(ix) and len(np.unique(y[ix]))==2
    return ix


def correct_prior(p,source,target):
    """Case-control intercept correction; approximate for a pretrained ICL model."""
    return expit(logit(np.clip(p,1e-7,1-1e-7))+logit(target)-logit(source))


def positive_column(probabilities,classes):
    classes=np.asarray(classes).astype(str);positive=np.flatnonzero(np.isin(classes,['1','1.0','True','true']))
    p=np.asarray(probabilities)
    if len(positive)!=1 or p.ndim!=2 or p.shape[1]!=len(classes):raise ValueError('Invalid binary probability/class mapping')
    result=p[:,positive[0]]
    assert np.isfinite(result).all() and ((result>=0)&(result<=1)).all()
    return result


class LocalFoundation:
    def __init__(self,family,cfg):
        self.family,self.cfg=family,cfg;self.device='cuda:0' if torch.cuda.is_available() else 'cpu'
        self.model=None
        if family=='tabh2o':
            from h2ofm import TabH2O
            assert cfg['tabh2o_dir'],'Attach local TabH2O config.json and model.safetensors'
            self.model=TabH2O.from_pretrained(cfg['tabh2o_dir'],device=self.device,local_files_only=True)

    def fit(self,x,y,seed):
        if self.family=='tabicl':
            from tabicl import TabICLClassifier
            self.model=TabICLClassifier(n_estimators=self.cfg['estimators'],batch_size=1,kv_cache=True,
                model_path=self.cfg['tabicl_checkpoint'],allow_auto_download=False,device=self.device,
                use_amp=self.device.startswith('cuda'),use_fa3=False,offload_mode='cpu',
                random_state=seed,n_jobs=self.cfg['threads'],verbose=False)
            self.model.fit(x,y)
        self.x,self.y,self.seed=x,y,seed

    def predict(self,x):
        if self.family=='tabicl':return positive_column(self.model.predict_proba(x),self.model.classes_)
        result=self.model.classify(self.x,self.y,x,n_estimators=self.cfg['estimators'],random_state=self.seed)
        return positive_column(result.probabilities,result.classes)

    def release_context(self):
        self.x=self.y=None
        if self.family=='tabicl':self.model=None
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()


def candidates(cfg):
    sizes=cfg['context_sizes']
    records=[dict(context=n,policy='all_positive',view='raw') for n in sizes]
    records.extend([dict(context=sizes[0],policy='all_positive',view='precision'),
                    dict(context=sizes[0],policy='natural',view='raw')])
    return records if not cfg['smoke'] else records[:1]


def infer(backend,frame,y,train,apply,p,seed,cfg,folder):
    """Resume completed query batches and contexts; never pickle the huge KV cache."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);done=folder/'done.json'
    sig=signature(dict(train=train.tolist(),apply=apply.tolist(),p=p,seed=seed,
        bags=cfg['context_bags'],estimators=cfg['estimators'],backend=backend.family))
    if done.exists():
        record=load(done);assert record['signature']==sig and record['prediction_sha256']==sha(folder/'prediction.npz')
        return read_npz(folder/'prediction.npz')['score'],record
    total=np.zeros(len(apply),dtype=float);prior=float(np.mean(y[train]));metadata=[]
    assert not np.intersect1d(train,apply).size
    for bag in range(cfg['context_bags']):
        check(cfg);bagdir=folder/f'context_{bag}';bagdir.mkdir(exist_ok=True)
        ix=context_indices(train,y,p['context'],seed+bag*7919,p['policy']);source=float(np.mean(y[ix]))
        cp=bagdir/'ids.npz'
        if cp.exists():assert np.array_equal(read_npz(cp)['ids'],ix)
        else:save_npz(cp,ids=ix)
        scores=np.empty(len(apply));start=0;fitted=False;batch=cfg['query_batch']
        try:
            while start<len(apply):
                check(cfg);path=bagdir/f'query_{start}.npz';marker=path.with_suffix('.json')
                if path.exists() and marker.exists():
                    assert load(marker)['sha256']==sha(path)
                    cached=read_npz(path);end=start+len(cached['score']);assert end<=len(apply) and np.array_equal(cached['ids'],apply[start:end])
                    scores[start:end]=cached['score'];start=end;continue
                if not fitted:
                    backend.fit(frame.iloc[ix],y[ix],seed+bag*7919);fitted=True
                end=min(len(apply),start+batch)
                try:
                    raw=backend.predict(frame.iloc[apply[start:end]])
                except torch.cuda.OutOfMemoryError:
                    if batch==1:raise
                    batch=max(1,batch//2);torch.cuda.empty_cache();print('Reduce query batch to',batch,flush=True);continue
                score=correct_prior(raw,source,prior);assert len(score)==end-start
                save_npz(path,ids=apply[start:end],score=score);dump(marker,dict(sha256=sha(path)))
                scores[start:end]=score;start=end
                if start%max(batch,20*batch)==0 or start==len(apply):print(backend.family,folder.name,'context',bag,'query',start,'/',len(apply),flush=True)
        finally:backend.release_context()
        total+=scores;metadata.append(dict(rows=len(ix),positive=int(y[ix].sum()),source_prior=source,target_prior=prior,
            ids_sha256=sha(cp),class_mapping='explicit model classes, never inferred from predicted labels'))
    total/=cfg['context_bags'];save_npz(folder/'prediction.npz',ids=apply,score=total)
    record=dict(signature=sig,prediction_sha256=sha(folder/'prediction.npz'),contexts=metadata,training_rows=len(train),apply_rows=len(apply),
        params=p,local_only=True,gradient_finetune=False,prior_correction='case-control intercept, approximate for ICL',backend=backend.device)
    dump(done,record);return total,record
