"""Raw strings, fixed role IDs, and training-only numeric/category preprocessing."""
from decimal import Decimal,InvalidOperation
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.preprocessing import QuantileTransformer,StandardScaler
from .common import dump,sha,signature

TARGET='is_fraud'
NUM=['amount_usd','hours_since_last_txn','txn_count_last_24h','distance_from_home_km','card_age_months',
     'customer_age','account_balance_usd','cvv_retry_count','velocity_score','time_of_day_hour','day_of_week',
     'merchant_risk_score','prior_disputes']
DECIMAL=['amount_usd','hours_since_last_txn','distance_from_home_km','account_balance_usd','velocity_score','merchant_risk_score']
ROLE_FILES={'fit':'oof_fit_v4.csv','select':'select_predictions.csv','audit':'audit_predictions.csv'}


def find_root(root,files,explicit=None,optional=False):
    if explicit is not None:
        p=Path(explicit)
        if all((p/n).is_file() for n in files):return p
        raise FileNotFoundError(f'Missing {files} directly in {p}')
    roots=sorted({p.parent for p in Path(root).rglob(files[0]) if all((p.parent/n).is_file() for n in files)})
    roots=[p for p in roots if not any(q in p.parents for q in roots)]
    if not roots and optional:return None
    if len(roots)!=1:raise ValueError(f'Set explicit input root. Complete candidates: {roots}')
    return roots[0]


def splits(ix,y,groups,n,seed):
    ix=np.asarray(ix);g=groups[ix]
    if len(np.unique(g))==len(g):return list(StratifiedKFold(n,shuffle=True,random_state=seed).split(ix,y[ix]))
    _,inv=np.unique(g,return_inverse=True);random=np.random.default_rng(seed).permutation(inv.max()+1)[inv]
    return list(GroupKFold(n).split(ix,groups=random))


def binary(s):
    result=s.astype(str).str.lower().map({'0':0,'1':1,'0.0':0,'1.0':1,'false':0,'true':1})
    if result.isna().any():raise ValueError('Non-binary target')
    return result.to_numpy(dtype=np.int64)


def read_data(cfg):
    comp=Path(cfg['competition_root']);tr=pd.read_csv(comp/'train.csv',dtype=str,keep_default_na=False)
    te=pd.read_csv(comp/'test.csv',dtype=str,keep_default_na=False);sample=pd.read_csv(comp/'sample_submission.csv')
    cols=[c for c in tr if c not in ['id',TARGET]]
    assert len(cols)==24 and all(n in cols for n in NUM)
    assert list(te.columns)==['id']+cols and tr.id.is_unique and te.id.is_unique and sample.id.is_unique
    assert set(sample.id.astype(str))==set(te.id)
    assert not set(tr.id)&set(te.id),'Train/test IDs overlap'
    te=te.set_index('id').loc[sample.id.astype(str)].reset_index()
    if not cfg['smoke']:assert len(tr)==699960 and len(te)==299984,'FULL needs complete competition CSV'
    y=binary(tr[TARGET]);ids=tr.id.astype(np.int64).to_numpy();groups=pd.util.hash_pandas_object(tr[cols],index=False).to_numpy()
    base=cfg.get('baseline_root');roles={};baseline={}
    if base:
        ix=pd.Series(np.arange(len(tr)),index=ids)
        for role,name in ROLE_FILES.items():
            p=Path(base)/name;d=pd.read_csv(p,usecols=['id',TARGET]);baseline[name]=sha(p)
            assert d.id.is_unique and d.id.isin(ix.index).all()
            roles[role]=ix.loc[d.id].to_numpy();assert np.array_equal(binary(d[TARGET]),y[roles[role]])
        role_source='V4 historical FIT/SELECT/AUDIT; directly comparable only to models trained with these same role exclusions'
    else:
        parts=[b for a,b in splits(np.arange(len(tr)),y,groups,5,cfg['seed'])]
        roles=dict(fit=np.concatenate(parts[:3]),select=parts[3],audit=parts[4]);role_source='New fixed 60/20/20 group-disjoint roles; align tree training to role_map.csv'
    combined=np.concatenate(list(roles.values()));assert len(combined)==len(tr) and len(np.unique(combined))==len(tr)
    for a,b in [('fit','select'),('fit','audit'),('select','audit')]:assert not np.intersect1d(groups[roles[a]],groups[roles[b]]).size
    for ix in roles.values():assert len(np.unique(y[ix]))==2
    frame=pd.concat([tr[cols],te[cols]],ignore_index=True)
    roles.update(full=np.arange(len(tr)),test=np.arange(len(tr),len(frame)))
    contract=dict(files={n:sha(comp/n) for n in ['train.csv','test.csv','sample_submission.csv']},baseline=baseline,
        role_hash=signature({k:v.tolist() for k,v in roles.items()}),role_source=role_source)
    return frame,y,ids,sample,groups,roles,contract


def decimal_fields(value):
    try:
        d=Decimal(str(value))
        if not d.is_finite():raise InvalidOperation
        # Fraction and precision are computed before any float32 conversion.
        text=format(abs(d),'f');fraction=text.partition('.')[2]
        cents=int((abs(d)%1)*100)
        return cents,len(fraction),int(abs(d)%10)
    except (InvalidOperation,ValueError,OverflowError):return -1,-1,-1


def view(frame,precision=True):
    out=pd.DataFrame(index=frame.index)
    for col in frame:
        if col in NUM:out[col]=pd.to_numeric(frame[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
        else:out[col]=frame[col].replace('',None).astype(object)
    if precision:
        for col in DECIMAL:
            unique=pd.unique(frame[col]);mapping={s:decimal_fields(s) for s in unique}
            fields=np.array([mapping[s] for s in frame[col]],dtype=np.int16)
            for j,name in enumerate(['cent','decimal_length','last_integer_digit']):out[col+'__'+name]=fields[:,j].astype(str)
        for col,period in [('time_of_day_hour',24),('day_of_week',7)]:
            a=out[col].to_numpy();out[col+'__sin']=np.sin(a*2*np.pi/period);out[col+'__cos']=np.cos(a*2*np.pi/period)
        out['amount_balance_logratio']=np.log1p(abs(out.amount_usd))-np.log1p(abs(out.account_balance_usd))
    return out


class Encoder:
    """No target encoding; all vocab, medians and quantiles fit on supplied training rows."""
    def fit(self,frame,seed=20):
        self.num=frame.select_dtypes(include=np.number).columns.tolist();self.cat=[c for c in frame if c not in self.num]
        raw=frame[self.num].to_numpy(dtype=float);raw[~np.isfinite(raw)]=np.nan
        self.median=np.nanmedian(raw,axis=0);self.median=np.nan_to_num(self.median)
        filled=np.where(np.isnan(raw),self.median,raw);self.variable=np.ptp(filled,axis=0)>1e-12
        # Remove constant columns before PLE bin construction; indicators retain missingness.
        self.quantile=None
        if self.variable.any():
            self.quantile=QuantileTransformer(n_quantiles=min(1000,len(frame)),output_distribution='normal',
                subsample=min(100000,len(frame)),random_state=seed).fit(filled[:,self.variable])
        self.maps=[]
        for c in self.cat:
            values=frame[c].fillna('__MISSING__').astype(str);counts=values.value_counts()
            levels=sorted(counts[counts>=min(20,max(1,len(frame)//1000))].index.tolist())
            self.maps.append({s:i+1 for i,s in enumerate(levels)})
        self.cardinalities=[len(m)+1 for m in self.maps]
        return self

    def transform(self,frame):
        a=frame[self.num].to_numpy(dtype=float);a[~np.isfinite(a)]=np.nan;missing=np.isnan(a).astype('float32')
        a=np.where(np.isnan(a),self.median,a)
        a=self.quantile.transform(a[:,self.variable]).astype('float32') if self.quantile is not None else np.empty((len(frame),0),'float32')
        # Missing indicators may be constant; linear embeddings handle them separately from PLE.
        x=np.column_stack([a,missing]).astype('float32')
        cats=np.column_stack([frame[c].fillna('__MISSING__').astype(str).map(m).fillna(0).to_numpy(dtype=np.int64) for c,m in zip(self.cat,self.maps)])
        return np.nan_to_num(x,nan=0,posinf=5,neginf=-5),cats
