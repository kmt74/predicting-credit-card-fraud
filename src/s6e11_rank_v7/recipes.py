"""Mathematical reproductions of published recipes, not copies of notebook text."""
import numpy as np
from scipy.special import expit,logit
from scipy.stats import rankdata


def percentile(values):
    a=np.asarray(values,dtype=np.float64)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():raise ValueError('Need finite nonempty 1D scores')
    return (rankdata(a,method='average')-.5)/len(a)


def rank_logit(values,clip=None):
    p=percentile(values)
    if clip is not None:p=np.clip(p,clip,1-clip)
    return logit(p)


def zone_bottom(values,zone,rerank_before=True):
    score=percentile(values) if rerank_before else np.asarray(values,dtype=float).copy()
    if len(score)!=len(zone):raise ValueError('Zone length mismatch')
    score=score-2*np.asarray(zone,dtype=bool)
    return percentile(score)


def monya_v8(ag,a4,mz,zone,alpha=.70,mix=.70):
    # V8 uses clipping at 1e-6, an expit, and a rank before the convex blend.
    za=rank_logit(ag,1e-6);zb=rank_logit(a4,1e-6)
    extension=percentile(expit(za+alpha*(za-zb)))
    # Decimal complement avoids changing the literal 0.30 coefficient's floating arithmetic.
    complement=float(round(1-mix,12))
    fused=mix*extension+complement*percentile(mz)
    return zone_bottom(fused,zone,rerank_before=False)


def monya_v6(ag,a4,dennis_historical,zone):
    # Dennis v52 consumes the output of this historical recipe, not Monya v8.
    a,b,c=map(percentile,[ag,a4,dennis_historical])
    core=np.clip(a+.65*(a-b),0,1);front=.5*c+.5*core
    extension=np.clip(front+.06*(front-b),0,1)
    return zone_bottom(extension,zone,rerank_before=False)


def clipped_continuation(ag,ac,zone,alpha=.45,quantile=.99):
    a,b=rank_logit(ag),rank_logit(ac);gap=a-b;active=~np.asarray(zone,dtype=bool)
    if not active.any():raise ValueError('No rows outside zones for continuation cap')
    cap=float(np.quantile(np.abs(gap[active]),quantile))
    return zone_bottom(a+alpha*np.clip(gap,-cap,cap),zone),cap


def dennis_v52(parent_v6,alternative,alpha=.10,quantile=.95,tail_scale=3.,zone=None):
    a,b=rank_logit(parent_v6),rank_logit(alternative);gap=b-a
    cap=float(np.quantile(np.abs(gap),quantile))
    refined=a+(alpha/(1+np.abs(a)/tail_scale))*np.clip(gap,-cap,cap)
    # Exact source does NOT apply a new zone step after this operation.
    return (percentile(refined) if zone is None else zone_bottom(refined,zone)),cap


def displacement(a,b):
    x,y=rankdata(a),rankdata(b);delta=x-y
    return dict(changed=int(np.count_nonzero(delta)),mean_abs=float(np.mean(abs(delta))),
        p99_abs=float(np.quantile(abs(delta),.99)),max_abs=float(np.max(abs(delta))),
        rank_correlation=float(np.corrcoef(x,y)[0,1]))
