"""Lexical digit-trie, exact values, pooled fractions and training-only encodings."""
from decimal import Decimal,InvalidOperation
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from .core import splits,logodds,check

FLOATS=['amount_usd','hours_since_last_txn','distance_from_home_km','account_balance_usd','velocity_score','merchant_risk_score']
CATS=['merchant_category','card_type','auth_method','channel','device_type']
FLAGS=['is_foreign_transaction','is_new_merchant','used_vpn','ip_country_mismatch','billing_shipping_mismatch','is_ai_generated_scam_attempt']


def lexical(value):
    try:
        d=Decimal(str(value))
        if not d.is_finite():raise InvalidOperation
        text=format(abs(d),'f');integer,_,frac=text.partition('.');integer=integer.lstrip('0') or '0';frac=frac or ''
        return (int(d<0),len(integer),integer[:1],integer[:2],integer[:3],integer[-1:],integer[-2:],
            (frac+'00')[:2],(frac+'0')[:1],len(frac),str(d.to_integral_value(rounding='ROUND_FLOOR')))
    except (InvalidOperation,ValueError,OverflowError):return (0,0,'M','M','M','M','M','M','M',-1,'M')


class KeyBank:
    def __init__(self,frame,cfg):
        self.cfg=cfg;self.names=[];levels=[];keys=[];self.original=[];raw=[];self.native=pd.DataFrame(index=np.arange(len(frame)))
        self.native_cats=[];self.parts={};self.pools=[]
        def add(name,values):
            codes,unique=pd.factorize(values,sort=False,use_na_sentinel=False)
            if len(unique)>1:
                self.names.append(name);keys.append(codes.astype(np.int32));levels.append(len(unique));return len(keys)-1
            return None
        nums={}
        for col in frame:
            check(cfg);text=frame[col].astype(str)
            if col in FLAGS:
                v=text.str.lower().map({'false':0,'true':1,'0':0,'1':1,'0.0':0,'1.0':1})
                if v.isna().any():raise ValueError('Unknown flag '+col)
                self.native[col]=v.astype(str);self.native_cats.append(col);raw.append(v.to_numpy(dtype=float))
            elif col in CATS:
                self.native[col]=text.replace('','__MISSING__');self.native_cats.append(col)
                for level in sorted(text.unique()):raw.append((text==level).to_numpy(dtype=float))
            else:
                num=pd.to_numeric(text,errors='coerce').to_numpy(float);nums[col]=num
                self.native[col]=num
                raw.append(np.nan_to_num(np.sign(num)*np.log1p(abs(num)),nan=0.,posinf=0.,neginf=0.))
                raw.append((~np.isfinite(num)).astype(float))
            index=add('exact::'+col,text)
            if index is not None:self.original.append(index)
        names=['sign','integer_length','prefix1','prefix2','prefix3','suffix1','suffix2','fraction2','fraction1','decimal_length','floor']
        for col in FLOATS:
            check(cfg);text=frame[col].astype(str);mapping={v:lexical(v) for v in text.unique()}
            part=np.array([mapping[v] for v in text],dtype=object);self.parts[col]=part
            for j,name in enumerate(names):add(col+'::'+name,part[:,j].astype(str))
            self.native[col+'__fraction2']=part[:,7].astype(str);self.native_cats.append(col+'__fraction2')
            self.native[col+'__prefix2']=part[:,3].astype(str);self.native_cats.append(col+'__prefix2')
            value=nums[col];raw.append(np.nan_to_num(value-np.floor(value),nan=0.))
        self.digit_end=len(keys)
        # Fixed domain interactions; no label-based pair discovery on held-out rows.
        pairs=[('merchant_category','merchant_risk_score'),('is_foreign_transaction','ip_country_mismatch'),
            ('merchant_category','amount_usd'),('txn_count_last_24h','velocity_score'),('merchant_category','customer_age'),
            ('customer_age','card_age_months'),('auth_method','used_vpn'),('channel','is_ai_generated_scam_attempt')]
        for a,b in pairs:
            bb=frame[b].astype(str)
            if b in ['amount_usd','velocity_score']:bb=pd.Series(np.floor(np.log1p(abs(nums[b]))*4)).astype(str)
            add('joint::'+a+'*'+b,pd.MultiIndex.from_arrays([frame[a].astype(str),bb]))
        for columns in [['amount_usd','account_balance_usd'],['velocity_score','merchant_risk_score'],FLOATS]:
            cells=np.column_stack([self.parts[c][:,7].astype(str) for c in columns]);codes,unique=pd.factorize(cells.ravel(),sort=False)
            self.pools.append((codes.reshape(cells.shape).astype(np.int32),len(unique),len(columns)))
        for col,period in [('time_of_day_hour',24),('day_of_week',7)]:
            a=nums[col];raw.extend([np.sin(a*2*np.pi/period),np.cos(a*2*np.pi/period)])
        a,b=nums['amount_usd'],nums['account_balance_usd'];raw.extend([np.sign(a)*np.log1p(abs(a)/(abs(b)+1)),np.log1p(abs(a))-np.log1p(abs(b))])
        self.codes=np.column_stack(keys);self.levels=levels;self.raw=np.nan_to_num(np.column_stack(raw)).astype(np.float32)
        self.original=np.array(self.original,dtype=int)
        self.continuous=np.column_stack([nums[c] for c in FLOATS])
        columns=[frame[c].astype(str).to_numpy() for c in frame if c not in FLOATS]
        for c in FLOATS:columns.extend([self.parts[c][:,7].astype(str),self.parts[c][:,3].astype(str)])
        self.sparse_categories=np.column_stack(columns)
        self.hierarchy=[]
        for c in FLOATS:
            name='exact::'+c
            if name not in self.names:continue
            cent=np.array([int(v) if str(v).isdigit() else 100 for v in self.parts[c][:,7]],dtype=np.int32)
            codes,unique=pd.factorize(pd.MultiIndex.from_arrays([cent,self.parts[c][:,1].astype(str)]),sort=False)
            self.hierarchy.append(dict(column=c,index=self.names.index(name),cent=cent,combo=codes.astype(np.int32),levels=len(unique)))

    def indices(self,view):
        if view=='exact':return self.original
        if view=='digit':return np.arange(self.digit_end)
        return np.arange(len(self.levels))

    def encode(self,fit,apply,y,view,smooth,counts=True):
        assert (y[fit]>=0).all();prior=float(np.mean(y[fit]));rates=[];support=[]
        for j in self.indices(view):
            c=self.codes[:,j];n=self.levels[j];count=np.bincount(c[fit],minlength=n);total=np.bincount(c[fit],weights=y[fit],minlength=n)
            rates.append(logodds((total[c[apply]]+smooth*prior)/(count[c[apply]]+smooth)))
            if counts:support.append(np.log1p(count[c[apply]]))
        if view=='hier':
            currency=[h for h in self.hierarchy if h['column'] in ['amount_usd','account_balance_usd']]
            pc=sum((np.bincount(h['cent'][fit],minlength=101) for h in currency),np.zeros(101))/max(1,len(currency))
            ps=sum((np.bincount(h['cent'][fit],weights=y[fit],minlength=101) for h in currency),np.zeros(101))/max(1,len(currency))
            pooled=(ps+50*prior)/(pc+50)
            for h in self.hierarchy:
                cent=h['cent'];combo=h['combo'];n=h['levels'];j=h['index'];exact=self.codes[:,j]
                cc=np.bincount(cent[fit],minlength=101);cs=np.bincount(cent[fit],weights=y[fit],minlength=101)
                parent=pooled if h['column'] in ['amount_usd','account_balance_usd'] else np.full(101,prior)
                strength=self.cfg['hierarchy_parent'];cr=(cs+strength*parent)/(cc+strength)
                nc=np.bincount(combo[fit],minlength=n);ns=np.bincount(combo[fit],weights=y[fit],minlength=n)
                cp=np.full(n,prior);cp[combo]=cr[cent];rr=(ns+smooth*cp)/(nc+smooth)
                ec=np.bincount(exact[fit],minlength=self.levels[j]);es=np.bincount(exact[fit],weights=y[fit],minlength=self.levels[j])
                rates[j]=logodds((es[exact[apply]]+smooth*rr[combo[apply]])/(ec[exact[apply]]+smooth))
                rates.extend([logodds(cr[cent[apply]]),logodds(rr[combo[apply]])])
        if view!='exact':
            for codes,n,fields in self.pools:
                count=np.bincount(codes[fit].ravel(),minlength=n)/fields
                total=np.bincount(codes[fit].ravel(),weights=np.repeat(y[fit],fields),minlength=n)/fields
                pooled=(total+50*prior)/(count+50)
                for k in range(fields):rates.append(logodds(pooled[codes[apply,k]]))
        result=rates+support
        if view!='exact':result.append(self.raw[apply].T)
        return np.vstack(result).T.astype(np.float32)

    def design(self,fit,apply,y,groups,spec,seed):
        if spec['view']=='native':return fit,apply
        if spec['view']=='raw':return self.raw[fit].copy(),self.raw[apply].copy()
        if spec['view']=='spline':return self.sparse_design(fit,apply)[:2]
        result=None
        for a,b in splits(fit,y,groups,self.cfg['inner_folds'],seed):
            check(self.cfg);v=self.encode(fit[a],fit[b],y,spec['view'],spec['smooth'],spec['counts'])
            if result is None:result=np.empty((len(fit),v.shape[1]),np.float32)
            result[b]=v
        valid=self.encode(fit,apply,y,spec['view'],spec['smooth'],spec['counts'])
        assert np.isfinite(result).all() and np.isfinite(valid).all()
        return result,valid

    def sparse_design(self,fit,apply):
        from scipy import sparse
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import SplineTransformer,OneHotEncoder
        imputer=SimpleImputer(strategy='median',keep_empty_features=True)
        a=imputer.fit_transform(self.continuous[fit]);b=imputer.transform(self.continuous[apply])
        a=np.sign(a)*np.log1p(abs(a));b=np.sign(b)*np.log1p(abs(b));variable=np.ptp(a,axis=0)>1e-8
        spline=None
        if variable.any():
            spline=SplineTransformer(n_knots=self.cfg['spline_knots'],degree=3,knots='quantile',extrapolation='constant',include_bias=False,sparse_output=True)
            sa=spline.fit_transform(a[:,variable]);sb=spline.transform(b[:,variable])
        else:sa=sparse.csr_matrix((len(fit),0));sb=sparse.csr_matrix((len(apply),0))
        ohe=OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=self.cfg['spline_rare'],max_categories=256,sparse_output=True,dtype=np.float32)
        oa=ohe.fit_transform(self.sparse_categories[fit]);ob=ohe.transform(self.sparse_categories[apply])
        scaler=StandardScaler().fit(self.raw[fit]);ra=scaler.transform(self.raw[fit]);rb=scaler.transform(self.raw[apply])
        x=sparse.csr_matrix(sparse.hstack([sa,oa,sparse.csr_matrix(ra)]),dtype=np.float32)
        v=sparse.csr_matrix(sparse.hstack([sb,ob,sparse.csr_matrix(rb)]),dtype=np.float32)
        return x,v,dict(imputer=imputer,variable=variable,spline=spline,ohe=ohe,scaler=scaler)

    def naive_bayes(self,fit,apply,y,smooth=50):
        prior=float(np.mean(y[fit]));evidence=self.encode(fit,apply,y,'exact',smooth,False)-logodds(prior)
        return logodds(prior)+evidence.sum(1)
