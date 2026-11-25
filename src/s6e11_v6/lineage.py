"""Split helpers and genuine crossfit GLM margins, conditional on frozen config."""
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold,GroupKFold,StratifiedKFold

from .core import atomic_npz,check_budget,dump,hash_object
from .features import glm_fit


def splits(indices,y,groups,n,seed,stratify=True):
    g=groups[indices]
    if len(np.unique(g))==len(g):
        model=StratifiedKFold(n,shuffle=True,random_state=seed) if stratify else KFold(n,shuffle=True,random_state=seed)
        return list(model.split(indices,y[indices] if stratify else None))
    _,inv=np.unique(g,return_inverse=True)
    random_group=np.random.default_rng(seed).permutation(inv.max()+1)[inv]
    return list(GroupKFold(n).split(indices,groups=random_group))


def crossfit_margin(bank,ix,y,smoothing,policy,cfg,folder,seed):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    result=np.full(len(ix),np.nan,np.float32);lineage=[]
    for fold,(a,b) in enumerate(splits(ix,y,bank.groups,cfg['margin_folds'],seed,False)):
        check_budget();path=folder/f'fold_{fold}.npz'
        signature=dict(train=hash_object(ix[a].tolist()),valid=hash_object(ix[b].tolist()),smoothing=smoothing,policy=policy)
        if path.exists():
            with np.load(path) as z:
                assert str(z['signature'])==hash_object(signature);pred=z['score']
        else:
            x,v,_=bank.design(ix[a],ix[b],y,smoothing,seed+fold,policy)
            model=glm_fit(x,y[ix[a]],cfg['threads']);pred=model.decision_function(v).astype(np.float32)
            atomic_npz(path,score=pred,signature=np.array(hash_object(signature)));del x,v,model
        result[b]=pred;lineage.append(signature)
    assert np.isfinite(result).all()
    dump(folder/'lineage.json',dict(folds=lineage,level='GLM and encoder refitted excluding validation group',
         caveat='OOF conditional on frozen recipe; not nested evaluation of prior hyperparameter selection'))
    return result
