import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .core import dump


def run(frame,roles,y,out,cfg,bank):
    from pathlib import Path
    out=Path(out);n=len(roles['full']);summary=[]
    for col in frame:
        a,b=frame.iloc[:n][col],frame.iloc[n:][col]
        number=pd.to_numeric(a,errors='coerce');test_number=pd.to_numeric(b,errors='coerce')
        rec=dict(feature=col,unique_train=int(a.nunique()),unique_test=int(b.nunique()),
                 unseen_test_rate=float((~b.isin(a.unique())).mean()),
                 missing_train=int(a.isin(['','NaN','nan','None']).sum()))
        if number.notna().mean()>.99 and len(b):
            rec['ks_train_test']=float(ks_2samp(number.iloc[::max(1,len(a)//20000)],
                 test_number.iloc[::max(1,len(b)//20000)]).statistic)
            rec['decimal_precision_max']=int(a.astype(str).str.split('.').str[-1].str.len().max())
        summary.append(rec)
    pd.DataFrame(summary).to_csv(out/'data_profile_features.csv',index=False)
    rng=np.random.default_rng(cfg['seed']);size=min(2000 if cfg['smoke'] else 20000,n,len(frame)-n)
    ix=np.r_[rng.choice(n,size,replace=False),n+rng.choice(len(frame)-n,size,replace=False)]
    origin=np.r_[np.zeros(size),np.ones(size)];a,b=train_test_split(np.arange(len(ix)),test_size=.3,
                    stratify=origin,random_state=cfg['seed'])
    from lightgbm import LGBMClassifier
    model=LGBMClassifier(n_estimators=40 if cfg['smoke'] else 100,num_leaves=8,max_depth=3,
                         n_jobs=cfg['threads'],verbosity=-1,random_state=cfg['seed'])
    model.fit(bank.raw[ix[a]],origin[a]);auc=float(roc_auc_score(origin[b],model.predict_proba(bank.raw[ix[b]])[:,1]))
    dump(out/'data_profile.json',dict(rows_train=n,rows_test=len(frame)-n,positive=int(y[:n].sum()),
          prevalence=float(y[:n].mean()),roles={r:dict(rows=len(roles[r]),positive=int(y[roles[r]].sum()))
          for r in ['fit','select','audit']},duplicate_feature_rows=int(n-len(np.unique(bank.groups[:n]))),
          adversarial_validation=dict(auc=auc,rows_per_domain=size,uses_fraud_labels=False,
             interpretation='Label-free drift diagnostic; not evidence that individual features should be removed'),
          audit='Historical reused development audit; not sealed'))
    if (out/'anchors.npz').exists():
        with np.load(out/'anchors.npz') as anchors:
            dump(out/'baseline_reproduction.json',dict(column='a0.5|logistic_rank',
                 metrics={r:float(roc_auc_score(y[roles[r]],anchors[r])) for r in ['select','audit']},
                 public_auc_from_user_image=.95146,new_public_score=None,
                 id_label_contract='Validated against original V4 role IDs/labels by data.prepare'))
