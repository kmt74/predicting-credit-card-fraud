import hashlib,json,os,shutil,time
from pathlib import Path
import numpy as np
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold,GroupKFold


class Paused(RuntimeError):pass


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def signature(value):return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str)+'\n',encoding='utf-8');os.replace(tmp,p)


def npz(path,**arrays):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    os.replace(tmp,p)


def read(path):
    with np.load(path,allow_pickle=False) as d:return {k:d[k] for k in d.files}


def logodds(p):return logit(np.clip(p,1e-6,1-1e-6))


def splits(ix,y,groups,n,seed):
    ix=np.asarray(ix);g=groups[ix]
    if len(np.unique(g))==len(g):return list(StratifiedKFold(n,shuffle=True,random_state=seed).split(ix,y[ix]))
    _,inverse=np.unique(g,return_inverse=True);shuffled=np.random.default_rng(seed).permutation(inverse.max()+1)[inverse]
    return list(GroupKFold(n).split(ix,y[ix],shuffled))


def check(cfg):
    if time.time()>=float(os.environ.get('V11_DEADLINE','inf')):raise Paused('Session/total time budget reached; preserve v11_run and resume same release')
    if shutil.disk_usage(cfg['out']).free<cfg['min_free_gb']*2**30:raise Paused('Disk reserve reached before fitting; preserve checkpoints and free space')


def defaults(smoke=False):
    return dict(revision='v11-final-1.0',smoke=smoke,seed=2026,folds=2 if smoke else 5,inner_folds=2 if smoke else 3,
        margin_folds=2 if smoke else 3,meta_folds=2 if smoke else 5,hpo_trials=1 if smoke else 8,
        hpo_seconds=30 if smoke else 900,rounds=8 if smoke else 6000,patience=3 if smoke else 250,
        epochs=2 if smoke else 40,neural_patience=2 if smoke else 8,batch=128 if smoke else 1024,
        model_seeds=[74],full_retune=True,include_neural=False,include_ranker=True,
        threads=2,session_hours=10.,total_hours=26.,min_free_gb=.02 if smoke else 1.,
        glm_max_iter=800,meta_rows=1000 if smoke else 40000,greedy_steps=3 if smoke else 20,
        post_rows=1000 if smoke else 40000,search_alpha=[0.,.1] if smoke else [-.1,0.,.05,.1,.2,.35],
        final_crossfit=True,hardware='AUTO',spline_knots=4 if smoke else 8,spline_rare=2 if smoke else 100,
        spline_max_iter=1000,hierarchy_parent=200.,greedy_bags=2 if smoke else 5,
        post_folds=2 if smoke else 5,post_min_gain=1e-5,post_modes=['none','soft'])


def recipes(cfg):
    def r(name,family,view='rich',smooth=50,counts=True,residual=False,C=.3,teacher='rich'):
        return dict(name=name,family=family,view=view,smooth=smooth,counts=counts,residual=residual,C=C,teacher_view=teacher)
    result=[r('glm_exact','glm','exact',50,False),r('glm_digit_s5','glm','digit',5),
        r('glm_joint_s50','glm','rich',50),r('glm_joint_s200','glm','rich',200,C=.1),
        r('glm_hier_s50','glm','hier',50),r('spline_additive','sparse','spline',C=.1),r('lgb_raw','lgb','raw'),
        r('lgb_digit','lgb','digit',20),r('lgb_residual_exact','lgb','rich',50,True,True,teacher='exact'),
        r('lgb_residual_rich','lgb','rich',50,True,True),r('xgb_residual_rich','xgb','rich',20,True,True),
        r('cat_native','cat','native'),r('cat_encoded','cat','rich',50)]
    if cfg['include_ranker']:result.append(r('xgb_global_rank','rank','rich',50))
    if cfg['include_neural']:result.append(r('tabm_encoded','tabm','rich',50))
    return result
