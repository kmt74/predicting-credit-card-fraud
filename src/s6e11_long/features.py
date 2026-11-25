"""Precision-aware views, train-only hierarchy and sparse spline/OHE."""
import json
from decimal import Decimal,InvalidOperation
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder,SplineTransformer

from s6e11_v6.core import check_budget,dump,hash_object,atomic_npz,logodds
from s6e11_v6.features import KeyBank as LegacyBank,FLOATS
from s6e11_v6.lineage import splits


def decimal_parts(text):
    try:value=Decimal(str(text))
    except InvalidOperation:return ('__MISSING__',0,0,0,0,0,0,0)
    if not value.is_finite():return ('__MISSING__',0,0,0,0,0,0,0)
    fixed=format(value,'f');whole=int(abs(value));digits=str(whole)
    frac=(fixed.split('.')[1] if '.' in fixed else '').ljust(2,'0')
    canonical=format(value.normalize(),'f') if value else '0'
    precision=max(0,-value.as_tuple().exponent)
    return canonical,int(frac[:2]),whole%100,len(digits),int(digits[:2]),int(value<0),precision,whole%1000


class FeatureBank:
    def __init__(self,frame,cfg):
        self.legacy=LegacyBank(frame,cfg);self.groups=self.legacy.groups;self.cfg=cfg
        self.codes=[];self.names=[];self.levels=[];self.parents={};self.digits={};self.precision={}
        raw=[];numeric=[];cats=[];native=frame.copy();sparse_categories=[]
        def add(name,values):
            codes,values0=pd.factorize(values,sort=False,use_na_sentinel=False)
            self.names.append(name);self.codes.append(codes.astype('int32'));self.levels.append(len(values0))
            return len(self.names)-1
        self.exact={}
        for col in frame:
            check_budget();text=frame[col].astype(str);val=pd.to_numeric(text,errors='coerce').to_numpy(dtype='float64')
            if np.isfinite(val).mean()>.99:
                native[col]=val;numeric.append(col);v=np.nan_to_num(val,nan=0.,posinf=0.,neginf=0.)
                raw.extend([np.sign(v)*np.log1p(abs(v)),(~np.isfinite(val)).astype(float)])
                if col not in FLOATS:sparse_categories.append(text.to_numpy())
            else:
                native[col]=text.fillna('__MISSING__');cats.append(col);sparse_categories.append(native[col].to_numpy())
                for level in sorted(text.unique()):raw.append(text.eq(level).to_numpy(dtype=float))
            self.exact[col]=add('exact::'+col,text)
        self.continuous=np.column_stack([pd.to_numeric(frame[c],errors='coerce') for c in FLOATS]).astype('float64')
        self.numeric_names=numeric;self.native_columns=cats;self.native=native
        for j,col in enumerate(FLOATS):
            unique,inverse=np.unique(frame[col].astype(str),return_inverse=True)
            parts=[decimal_parts(v) for v in unique]
            canonical=np.array([p[0] for p in parts],dtype=object)[inverse]
            self.exact[col]=add('canonical::'+col,canonical)
            fields={name:np.array([p[k] for p in parts])[inverse] for k,name in enumerate(
                ['canonical','cent','last2','length','leading2','sign','precision','last3']) if k}
            self.digits[col]=fields;self.precision[col]=int(fields['precision'].max())
            for name in ['cent','last2','length','leading2','sign','last3']:
                add(col+'::'+name,fields[name])
            cent=fields['cent'];mag=fields['length']*2+fields['sign']
            combo=add(col+'::cent_magnitude',cent*100+mag)
            self.parents[col]=dict(cent=cent,combo=self.codes[combo],combo_levels=self.levels[combo],exact=self.exact[col])
            sparse_categories.extend([cent.astype(str),fields['length'].astype(str),fields['sign'].astype(str)])
            native[col+'__cent']=cent.astype(str);self.native_columns.append(col+'__cent')
        if 'time_of_day_hour' in frame:
            hour=pd.to_numeric(frame.time_of_day_hour).to_numpy();day=pd.to_numeric(frame.day_of_week).to_numpy()
            raw.extend([np.sin(hour*2*np.pi/24),np.cos(hour*2*np.pi/24),np.sin(day*2*np.pi/7),np.cos(day*2*np.pi/7)])
        a=pd.to_numeric(frame.amount_usd).to_numpy();b=pd.to_numeric(frame.account_balance_usd).to_numpy()
        raw.extend([np.sign(a)*np.log1p(abs(a)/(abs(b)+1)),np.log1p(abs(a))-np.log1p(abs(b))])
        self.raw=np.nan_to_num(np.column_stack(raw),nan=0.,posinf=0.,neginf=0.).astype('float32')
        self.sparse_categories=np.column_stack(sparse_categories)
        self.codes=np.column_stack(self.codes);self.parents_currency=['amount_usd','account_balance_usd']

    def stats(self,fit,apply,y,p):
        prior=float(np.mean(y[fit]));alpha=p.get('alpha',50.);strength=p.get('parent',2000.)
        def tally(c,n):return np.bincount(c[fit],minlength=n),np.bincount(c[fit],weights=y[fit],minlength=n)
        counts=[];rates=[];sums=[]
        for j,n in enumerate(self.levels):
            c,s=tally(self.codes[:,j],n);counts.append(c);sums.append(s);rates.append((s+alpha*prior)/(c+alpha))
        extras=[];pool_c=np.zeros(100);pool_s=np.zeros(100)
        for col in self.parents_currency:
            c,s=tally(self.parents[col]['cent'],100);pool_c+=c/len(self.parents_currency);pool_s+=s/len(self.parents_currency)
        pooled=(pool_s+50*prior)/(pool_c+50)
        for col,v in self.parents.items():
            c,s=tally(v['cent'],100);parent=pooled if col in self.parents_currency else np.full(100,prior)
            cent_rate=(s+strength*parent)/(c+strength)
            cc,ss=tally(v['combo'],v['combo_levels']);combo_parent=np.zeros(len(cc))+prior
            # Each combination code has one deterministic cent; no holdout labels used.
            combo_parent[v['combo']]=cent_rate[v['cent']]
            combo=(ss+alpha*combo_parent)/(cc+alpha)
            j=v['exact'];ec,es=counts[j],sums[j];exact_parent=np.zeros(len(ec))+prior
            exact_parent[self.codes[:,j]]=combo[v['combo']]
            rate=(es+alpha*exact_parent)/(ec+alpha)
            if p.get('hierarchy',True):rates[j]=rate
            extras.extend([logodds(cent_rate[v['cent'][apply]]),logodds(combo[v['combo'][apply]]),
                counts[j][self.codes[apply,j]]/(counts[j][self.codes[apply,j]]+alpha)])
        result=logodds(np.column_stack([r[self.codes[apply,j]] for j,r in enumerate(rates)]))
        count_source=np.arange(len(self.codes)) if p.get('transductive',False) else fit
        count=np.column_stack([np.log1p(np.bincount(self.codes[count_source,j],minlength=n)[self.codes[apply,j]])
                               for j,n in enumerate(self.levels)])
        return np.column_stack([result,count,*(extras if p.get('hierarchy',True) else []),self.raw[apply]]).astype('float32')

    def hierarchy_design(self,fit,apply,y,p,seed):
        alpha=p.get('alpha',50.);result=None
        for a,b in splits(fit,y,self.groups,self.cfg['inner_folds'],seed,False):
            check_budget();pp=dict(p)
            if p.get('policy','fixed')=='scaled':pp['alpha']=alpha*len(a)/len(fit)
            v=self.stats(fit[a],fit[b],y,pp)
            if result is None:result=np.empty((len(fit),v.shape[1]),'float32')
            result[b]=v
        val=self.stats(fit,apply,y,p);scaler=StandardScaler().fit(result)
        return scaler.transform(result).astype('float32'),scaler.transform(val).astype('float32'),dict(scaler=scaler,training_ids=fit,params=p)

    def sparse_design(self,fit,apply,p):
        imp=SimpleImputer(strategy='median',keep_empty_features=True);a=imp.fit_transform(self.continuous[fit]);b=imp.transform(self.continuous[apply])
        a=np.sign(a)*np.log1p(abs(a));b=np.sign(b)*np.log1p(abs(b))
        # Guard constant/low-cardinality numeric columns without fitting knots on holdout.
        variable=np.ptp(a,axis=0)>1e-12
        spline=SplineTransformer(n_knots=p.get('knots',16),degree=3,knots='quantile',extrapolation='constant',include_bias=False,sparse_output=True)
        if variable.any():sa=spline.fit_transform(a[:,variable]);sb=spline.transform(b[:,variable])
        else:sa=sparse.csr_matrix((len(fit),0));sb=sparse.csr_matrix((len(apply),0));spline=None
        ohe=OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=p.get('rare',100),max_categories=512,sparse_output=True,dtype=np.float32)
        oa=ohe.fit_transform(self.sparse_categories[fit]);ob=ohe.transform(self.sparse_categories[apply])
        scaler=StandardScaler().fit(self.raw[fit]);ra=scaler.transform(self.raw[fit]);rb=scaler.transform(self.raw[apply])
        return sparse.hstack([sa,oa,sparse.csr_matrix(ra)],format='csr',dtype=np.float32),sparse.hstack([sb,ob,sparse.csr_matrix(rb)],format='csr',dtype=np.float32),dict(imputer=imp,variable=variable,spline=spline,ohe=ohe,scaler=scaler)


class Designs:
    def __init__(self,bank,y,out,cfg):
        self.bank,self.y,self.out,self.cfg=bank,y,Path(out),cfg;self.root=self.out/'designs';self.root.mkdir(parents=True,exist_ok=True)

    def get(self,fit,apply,spec,p,seed):
        view=spec['view'];pp={k:p[k] for k in ['alpha','parent','policy','knots','rare','transductive'] if k in p}
        if view in ['hier','flat']:pp['hierarchy']=view=='hier'
        signature=dict(train=hash_object(fit.tolist()),apply=hash_object(apply.tolist()),view=view,params=pp,seed=seed)
        key=hash_object(signature);folder=self.root/key;folder.mkdir(exist_ok=True);path=folder/'done.json'
        expected=[folder/'train.npz',folder/'apply.npz'] if view=='sparse' else [folder/'train.joblib',folder/'apply.joblib']
        if path.exists() and all(p.exists() for p in expected):
            if view=='sparse':a=sparse.load_npz(folder/'train.npz');b=sparse.load_npz(folder/'apply.npz')
            else:a=joblib.load(folder/'train.joblib',mmap_mode='r');b=joblib.load(folder/'apply.joblib',mmap_mode='r')
            return a,b,folder
        if path.exists():path.unlink()  # Rebuild after eviction: no old commit marker over partially written arrays.
        check_budget();state={}
        if view=='legacy':a,b,scaler=self.bank.legacy.design(fit,apply,self.y,pp.get('alpha',50),seed,pp.get('policy','fixed'));state=dict(scaler=scaler)
        elif view in ['hier','flat']:a,b,state=self.bank.hierarchy_design(fit,apply,self.y,pp,seed)
        elif view=='sparse':a,b,state=self.bank.sparse_design(fit,apply,pp)
        elif view=='native':a,b=fit.copy(),apply.copy()
        else:
            scaler=StandardScaler().fit(self.bank.raw[fit]);a=scaler.transform(self.bank.raw[fit]);b=scaler.transform(self.bank.raw[apply]);state=dict(scaler=scaler)
        if view=='sparse':sparse.save_npz(folder/'train.npz',a);sparse.save_npz(folder/'apply.npz',b)
        else:joblib.dump(a,folder/'train.joblib');joblib.dump(b,folder/'apply.joblib')
        joblib.dump({**state,'training_ids':fit,'signature':signature},folder/'transform.joblib');dump(path,signature)
        return a,b,folder
