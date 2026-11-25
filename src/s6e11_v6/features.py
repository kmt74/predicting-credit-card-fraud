"""Canonical numeric keys, pooled empirical Bayes and label-isolated encodings."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .core import atomic_npz, check_budget, dump, logodds

FLOATS = ['amount_usd', 'hours_since_last_txn', 'distance_from_home_km',
          'account_balance_usd', 'velocity_score', 'merchant_risk_score']


class KeyBank:
    def __init__(self, frame, cfg):
        self.cfg = cfg
        self.groups = pd.util.hash_pandas_object(frame, index=False).to_numpy()
        codes, levels, names, raw, self.pools = [], [], [], [], []

        def add(name, values):
            c, vals = pd.factorize(values, sort=False, use_na_sentinel=False)
            if len(vals) > 1:
                codes.append(c.astype(np.int32)); levels.append(len(vals)); names.append(name)

        nums = {}
        for col in frame:
            check_budget()
            text = frame[col].astype(str)
            num = pd.to_numeric(text, errors='coerce').to_numpy(dtype=float)
            if np.isfinite(num).mean() > .99:
                v = np.nan_to_num(num, nan=0., posinf=0., neginf=0.)
                nums[col] = v
                add('value::'+col, np.round(v, 2))
                raw.append(np.sign(v)*np.log1p(abs(v)))
            else:
                add('value::'+col, text)
                raw.extend([text.eq(v).to_numpy() for v in sorted(text.unique())])
        cents = {}
        self.chars = np.zeros((len(frame), len(FLOATS), 20), np.uint8)
        alphabet = {c:i+1 for i,c in enumerate('0123456789.-')}
        for j, col in enumerate(FLOATS):
            v = nums[col]; integer = np.floor(abs(v)).astype(np.int64)
            length = np.floor(np.log10(np.maximum(integer,1))).astype(int)+1
            cent = np.rint((v-np.floor(v))*100).astype(np.int64) % 100
            cents[col] = cent
            values = dict(cent=cent, integer=np.floor(v), tens=np.floor(v/10),
                          tenths=np.floor(v*10+1e-6), leading1=length*10+integer//10**(length-1),
                          leading2=length*100+integer//10**np.maximum(length-2,0), length=length,
                          last2=integer%100, last3=integer%1000,
                          first_decimal=cent//10, second_decimal=cent%10)
            for name, val in values.items():
                add(col+'::'+name, val)
            # Canonical numeric characters, no language tokenizer or pretraining.
            unique, inverse = np.unique(np.round(v,2), return_inverse=True)
            table = np.zeros((len(unique),20),np.uint8)
            for k, val in enumerate(unique):
                text = f'{val:.2f}'
                assert len(text)+1 <= 20, 'Numeric string too long; no silent truncation'
                table[k,:len(text)] = [alphabet[c] for c in text]
                table[k,len(text)] = 13  # End of this numeric value.
            self.chars[:,j] = table[inverse]
        pairs = [('merchant_category','merchant_risk_score'),('merchant_category','channel'),
                 ('auth_method','device_type'),('is_foreign_transaction','ip_country_mismatch'),
                 ('is_new_merchant','day_of_week'),('time_of_day_hour','day_of_week'),
                 ('txn_count_last_24h','velocity_score'),('merchant_category','amount_usd'),
                 ('card_type','is_foreign_transaction'),('used_vpn','billing_shipping_mismatch')]
        for a,b in pairs:
            value = frame[b].astype(str)
            if b in ['amount_usd','velocity_score']:
                value = pd.Series(np.floor(np.log1p(abs(nums[b]))*2)).astype(str)
            add('joint::'+a+'*'+b, frame[a].astype(str)+'|'+value)
        for members, mode in [(FLOATS[:4],'cents'),(FLOATS[4:],'cents'),(FLOATS,'first_decimal')]:
            mat = np.column_stack([cents[c] if mode=='cents' else cents[c]//10 for c in members])
            cc, vals = pd.factorize(mat.ravel(), sort=False)
            self.pools.append((cc.reshape(mat.shape).astype(np.int32),len(vals),members,mode))
        self.codes = np.column_stack(codes)
        self.levels, self.names = levels, names
        self.raw = np.column_stack(raw).astype(np.float32)
        # Count features are label-free and identical at train/apply time.
        self.counts = np.column_stack([np.log1p(np.bincount(self.codes[:,j],minlength=n)[self.codes[:,j]])
                                      for j,n in enumerate(levels)]).astype(np.float32)

    def encode(self, fit, apply, y, smoothing):
        prior = float(np.mean(y[fit])); result = []
        for j,n in enumerate(self.levels):
            c = self.codes[:,j]
            count = np.bincount(c[fit],minlength=n)
            total = np.bincount(c[fit],weights=y[fit],minlength=n)
            result.append(((total+smoothing*prior)/(count+smoothing))[c[apply]])
        for codes,n,members,mode in self.pools:
            counts = np.array([np.bincount(codes[fit,j],minlength=n) for j in range(codes.shape[1])])
            sums = np.array([np.bincount(codes[fit,j],weights=y[fit],minlength=n) for j in range(codes.shape[1])])
            pooled = (sums.sum(0)+50*prior)/(counts.sum(0)+50)
            for j in range(codes.shape[1]):
                result.append(((sums[j]+2000*pooled)/(counts[j]+2000))[codes[apply,j]])
        return logodds(np.column_stack(result)).astype(np.float32)

    def design(self, fit, apply, y, smoothing, seed, policy='fixed'):
        groups = self.groups[fit]
        if len(np.unique(groups)) == len(fit):
            splits = KFold(self.cfg['inner_folds'],shuffle=True,random_state=seed).split(fit)
        else:
            _, inv = np.unique(groups,return_inverse=True)
            shuffled = np.random.default_rng(seed).permutation(inv.max()+1)[inv]
            splits = GroupKFold(self.cfg['inner_folds']).split(fit,groups=shuffled)
        te = None
        for a,b in splits:
            check_budget()
            effective_smoothing=smoothing*len(a)/len(fit) if policy=='scaled' else smoothing
            v = self.encode(fit[a],fit[b],y,effective_smoothing)
            if te is None:
                te = np.empty((len(fit),v.shape[1]),np.float32)
            te[b] = v
        qa = self.encode(fit,apply,y,smoothing)
        a = np.column_stack([te,self.counts[fit],self.raw[fit]])
        b = np.column_stack([qa,self.counts[apply],self.raw[apply]])
        scaler = StandardScaler().fit(a)
        return scaler.transform(a).astype(np.float32),scaler.transform(b).astype(np.float32),scaler


def glm_fit(x,y,threads):
    model = LogisticRegression(C=.3,solver='newton-cholesky',max_iter=200,tol=1e-9)
    with threadpool_limits(threads):
        model.fit(x,y)
    if model.n_iter_.max() >= 200:
        raise RuntimeError('GLM failed to converge; do not publish this run')
    return model
