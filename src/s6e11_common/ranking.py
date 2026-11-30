"""Generic rank transformations; no published prediction recipes or loaders."""
import numpy as np
from scipy.special import logit
from scipy.stats import rankdata


def percentile(values):
    a=np.asarray(values,dtype=np.float64)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():raise ValueError('Need finite nonempty 1D scores')
    return (rankdata(a,method='average')-.5)/len(a)


def rank_logit(values,clip=None):
    p=percentile(values)
    if clip is not None:p=np.clip(p,clip,1-clip)
    return logit(p)
