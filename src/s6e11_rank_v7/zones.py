import numpy as np
import pandas as pd
from scipy.stats import beta

FLAGS=['is_new_merchant','is_foreign_transaction','used_vpn','ip_country_mismatch',
       'billing_shipping_mismatch','is_ai_generated_scam_attempt']
FEATURES=['merchant_risk_score','velocity_score','cvv_retry_count','prior_disputes']+FLAGS


def binary_flag(series):
    values=series.astype(str).str.lower().str.strip()
    result=values.map({'true':1,'false':0,'0':0,'1':1,'0.0':0,'1.0':1})
    if result.isna().any():raise ValueError(f'Unexpected boolean encoding in {series.name}')
    return result.to_numpy(dtype=bool)


def masks(frame):
    m=pd.to_numeric(frame.merchant_risk_score,errors='raise').to_numpy()
    v=pd.to_numeric(frame.velocity_score,errors='raise').to_numpy()
    assert np.isfinite(m).all() and np.isfinite(v).all()
    clean=(pd.to_numeric(frame.cvv_retry_count).to_numpy()==0)&(pd.to_numeric(frame.prior_disputes).to_numpy()==0)
    for name in FLAGS:clean&=~binary_flag(frame[name])
    result=dict(Z1=m<13.1,Z2=(v<=4.1)&(m<=20.),Z3=clean&(v<=4.1)&(m<=33.8),Z4=clean&(v<=6.)&(m<=25.))
    result['union']=np.logical_or.reduce(list(result.values()))
    return result


def audit(train,test):
    tr,te=masks(train),masks(test);y=pd.to_numeric(train.is_fraud).to_numpy(dtype=int)
    assert set(np.unique(y))=={0,1};report={}
    for name,z in tr.items():
        n=int(z.sum());k=int(y[z].sum())
        # One-sided exact binomial bound; selection of public thresholds is adaptive.
        bound=float(beta.ppf(.95,k+1,n-k)) if n and k<n else 1.
        report[name]=dict(train_rows=n,train_frauds=k,train_fraction=float(z.mean()),test_rows=int(te[name].sum()),
            fraud_rate=float(k/n) if n else None,one_sided_95_upper=bound)
    return report,tr,te
