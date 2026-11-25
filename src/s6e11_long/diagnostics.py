import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from s6e11_v6.core import dump


def profile(frame,roles,y,bank,cfg,out):
    n=len(roles['full']);rows=[]
    for col in frame:
        a,b=frame.iloc[:n][col],frame.iloc[n:][col]
        rows.append(dict(feature=col,unique_train=int(a.nunique()),unique_test=int(b.nunique()),
            unseen_test=float((~b.isin(a.unique())).mean()),missing_train=int(a.isin(['','nan','NaN','None']).sum())))
    pd.DataFrame(rows).to_csv(out/'data_profile_features.csv',index=False)
    size=min(2000 if cfg['smoke'] else 20000,n,len(frame)-n);rng=np.random.default_rng(cfg['seed'])
    ix=np.r_[rng.choice(n,size,replace=False),n+rng.choice(len(frame)-n,size,replace=False)];origin=np.r_[np.zeros(size),np.ones(size)]
    a,b=train_test_split(np.arange(len(ix)),test_size=.3,stratify=origin,random_state=cfg['seed'])
    from lightgbm import LGBMClassifier
    m=LGBMClassifier(n_estimators=12 if cfg['smoke'] else 100,num_leaves=8,n_jobs=cfg['threads'],verbosity=-1,random_state=cfg['seed']).fit(bank.raw[ix[a]],origin[a])
    auc=float(roc_auc_score(origin[b],m.predict_proba(bank.raw[ix[b]])[:,1]))
    dump(out/'data_profile.json',dict(train_rows=n,test_rows=len(frame)-n,positive=int(y[:n].sum()),prevalence=float(y[:n].mean()),
        duplicate_feature_rows=int(n-len(np.unique(bank.groups[:n]))),precision=bank.precision,
        roles={r:dict(rows=len(roles[r]),positive=int(y[roles[r]].sum())) for r in ['fit','select','audit']},
        domain_classifier_auc=auc,domain_classifier_uses_fraud_labels=False,
        interpretation='Label-free drift; no automatic feature dropping; audit fraud metrics deferred until freeze'))
