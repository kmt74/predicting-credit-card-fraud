"""Discover low-risk rectangles on FIT labels only; freeze before SELECT tuning."""
import numpy as np
import pandas as pd
from scipy.stats import beta
from s6e11_rank_v7.zones import FLAGS,binary_flag


def arrays(frame):
    risk=pd.to_numeric(frame.merchant_risk_score).to_numpy(float);velocity=pd.to_numeric(frame.velocity_score).to_numpy(float)
    if not np.isfinite(risk).all() or not np.isfinite(velocity).all():raise ValueError('Missing/nonfinite zone numeric features')
    clean=(pd.to_numeric(frame.cvv_retry_count).to_numpy()==0)&(pd.to_numeric(frame.prior_disputes).to_numpy()==0)
    for col in FLAGS:clean&=~binary_flag(frame[col])
    return risk,velocity,clean


def apply_rules(frame,rules):
    risk,velocity,clean=arrays(frame);union=np.zeros(len(frame),bool)
    for r in rules:
        union|=(risk<=r['risk_max'])&(velocity<=r['velocity_max'])&(clean if r['clean'] else True)
    return union


def learn(frame,y,cfg):
    risk,velocity,clean=arrays(frame);candidates=[]
    # Same idea as public zero zones; thresholds derive from this FIT partition.
    for is_clean in [False,True]:
        for cap in [2.,4.,6.,8.,10.,20.,1e9]:
            eligible=(velocity<=cap)&(clean if is_clean else True);positive=eligible&(y==1)
            if not positive.any():continue
            boundary=float(np.floor(np.nextafter(risk[positive].min(),-np.inf)*10)/10)
            boundary=min(boundary,40.)
            mask=eligible&(risk<=boundary);n=int(mask.sum());k=int(y[mask].sum())
            upper=float(beta.ppf(.95,1,n)) if n else 1.
            if k or n<cfg['zone_min_rows'] or upper>cfg['zone_max_upper']:continue
            candidates.append(dict(rule=dict(clean=is_clean,velocity_max=cap,risk_max=boundary),mask=mask,
                fit_rows=n,fit_frauds=k,one_sided95_upper=upper))
    covered=np.zeros(len(frame),bool);chosen=[]
    for _ in range(cfg['max_zone_rules']):
        if not candidates:break
        best=max(candidates,key=lambda r:int((r['mask']&~covered).sum()));novel=int((best['mask']&~covered).sum())
        if novel<cfg['zone_min_novel']:break
        chosen.append({k:v for k,v in best.items() if k!='mask'});covered|=best['mask'];candidates.remove(best)
    return dict(rules=[r['rule'] for r in chosen],details=chosen,fit_rows=int(covered.sum()),fit_frauds=int(y[covered].sum()),
        source='Learned only on user FIT labels; no public threshold or prediction file used',
        caveat='Zero FIT fraud is sample evidence, not a guarantee on SELECT/AUDIT/test; bounds conditional after adaptive region selection')
