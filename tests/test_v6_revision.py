import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from s6e11_v6.core import config
from s6e11_v6.features import KeyBank,FLOATS
from s6e11_v6.lineage import crossfit_margin,splits
from s6e11_v6.prepare import native_frame
from s6e11_v6.experiments import sample_rows,recipes,train_bags,fixed_params
from s6e11_v6.experiments import refit,read
from s6e11_v6.core import atomic_npz,dump,digest
from s6e11_v6.blend import select,paired_ci
from s6e11_v6.trees import fit


def data(n=180):
    rng=np.random.default_rng(67);f=pd.DataFrame({col:np.round(rng.uniform(0,100,n),2).astype(str) for col in FLOATS})
    for name in ['merchant_category','channel','auth_method','device_type','is_foreign_transaction',
                 'ip_country_mismatch','is_new_merchant','day_of_week','time_of_day_hour','txn_count_last_24h',
                 'card_type','used_vpn','billing_shipping_mismatch']:
        f[name]=np.array(['a','b','c'])[np.arange(n)%3]
    return f,(np.arange(n)%4==0).astype(int)


class RevisionTests(unittest.TestCase):
    def test_teacher_excludes_heldout_row_labels_through_encoder_and_glm(self):
        f,y=data();cfg=config(True);bank=KeyBank(f,cfg);ix=np.arange(len(y))
        a,b=splits(ix,y,bank.groups,2,91,False)[0]
        changed=y.copy();changed[b]=1-changed[b]
        with tempfile.TemporaryDirectory() as tmp:
            p=crossfit_margin(bank,ix,y,10,'scaled',cfg,Path(tmp)/'a',91)
            q=crossfit_margin(bank,ix,changed,10,'scaled',cfg,Path(tmp)/'b',91)
            np.testing.assert_array_equal(p[b],q[b])
            self.assertTrue((Path(tmp)/'a/lineage.json').exists())

    def test_scaled_encoding_policy_and_native_categories_preserve_contract(self):
        f,y=data();f.loc[0,'amount_usd']='123456.78';cfg=config(True);bank=KeyBank(f,cfg)
        a,b,_=bank.design(np.arange(120),np.arange(120,180),y,10,17,'fixed')
        c,d,_=bank.design(np.arange(120),np.arange(120,180),y,10,17,'scaled')
        self.assertFalse(np.array_equal(a,c));self.assertTrue(np.isfinite(d).all())
        native,cats=native_frame(f)
        self.assertIn('merchant_category',cats);self.assertIn('amount_usd__cent',cats)
        self.assertEqual(native.amount_usd.dtype,np.dtype('float64'))
        self.assertEqual(native.amount_usd.iloc[0],123456.78)
        self.assertEqual(native.merchant_category.iloc[0],'a')

    def test_negative_sampling_positive_retention_ipw_and_prior_convention(self):
        y=np.r_[np.ones(30,dtype=int),np.zeros(600,dtype=int)];teacher=np.arange(len(y),dtype=float)
        spec=next(r for r in recipes() if r['name']=='lgb_neg25_ipw')
        ix,w,shift,info=sample_rows(y,spec,19,teacher)
        self.assertTrue(set(range(30))<=set(ix));self.assertEqual(shift,0.)
        np.testing.assert_array_equal(w[y[ix]==0],4.);np.testing.assert_array_equal(w[y[ix]==1],1.)
        spec=next(r for r in recipes() if r['name']=='lgb_neg25')
        _,_,shift,_=sample_rows(y,spec,19,teacher);self.assertAlmostEqual(shift,-np.log(.25))
        spec=next(r for r in recipes() if r['name']=='lgb_hard_ipw')
        ix,w,_,_=sample_rows(y,spec,19,teacher);hard=np.flatnonzero((y==0)&(teacher>=np.quantile(teacher[y==0],.9)))
        self.assertTrue(set(hard)<=set(ix));self.assertTrue(set(np.unique(w))<={1.,5.})

    def test_native_and_weighted_candidates_produce_valid_scores(self):
        f,y=data(240);raw,cats=native_frame(f);rng=np.random.default_rng(8)
        x=rng.normal(size=(240,10)).astype('float32')
        a=dict(x=x[:180],x_raw=x[:180,:4],y=y[:180],ids=np.arange(180),offset=np.full(180,-1.,'float32'),offset_oof=np.full(180,-1.,'float32'))
        b=dict(x=x[180:],x_raw=x[180:,:4],y=y[180:],ids=np.arange(180,240),offset=np.full(60,-1.,'float32'))
        cfg=config(True)
        for name in ['cat_native','cat_encoded','lgb_raw','lgb_weight2','lgb_neg25_ipw']:
            spec=next(r for r in recipes() if r['name']==name)
            _,score,count,_=next(train_bags(spec,fixed_params(spec),a,b,cfg,8,17,True,raw,cats))
            self.assertEqual(score.shape,(60,));self.assertTrue(np.isfinite(score).all());self.assertGreater(count,0)

    def test_outer_meta_training_never_includes_its_validation_rows(self):
        n=120;rng=np.random.default_rng(8);y=np.arange(n)%2;z=np.column_stack([rng.normal(size=n),np.arange(n)])
        cfg=config(True);calls=[]
        def choose(z0,y0,g,c,seed):return dict(kind='single',index=0),z0[:,0],[dict(recipe=dict(kind='single',index=0))]
        def fitting(z0,y0,r,p,c):calls.append(set(z0[:,1].astype(int)));return dict(kind='single',index=0)
        with patch('s6e11_v6.blend.choose_recipe',side_effect=choose),patch('s6e11_v6.blend.fit_policy',side_effect=fitting):
            selected=select(z,y,np.arange(n),cfg)
        self.assertEqual(len(calls),cfg['meta_folds']+1)
        for ids in calls[:-1]:self.assertEqual(len(ids),60)
        self.assertFalse(selected['accepted']);self.assertIn('ci95',selected['evidence'])

    def test_cluster_bootstrap_and_resume_serialization(self):
        y=np.tile([0,1],30);p=np.arange(60,dtype=float);groups=np.repeat(np.arange(30),2)
        ci=paired_ci(y,p,p,20,17,groups);self.assertEqual(ci,[0.,0.])
        f,y=data();cfg=config(True);bank=KeyBank(f,cfg)
        with tempfile.TemporaryDirectory() as tmp:
            p=crossfit_margin(bank,np.arange(len(y)),y,10,'fixed',cfg,tmp,91)
            q=crossfit_margin(bank,np.arange(len(y)),y,10,'fixed',cfg,tmp,91)
            np.testing.assert_array_equal(p,q)

    def test_all_candidates_rejected_single_stream_bank_exports_anchor_policy(self):
        y=np.tile([0,1],40);z=np.random.default_rng(8).normal(size=(80,1));cfg=config(True)
        selected=select(z,y,np.arange(80),cfg)
        self.assertFalse(selected['accepted']);self.assertEqual(selected['selected'],dict(kind='single',index=0))
        self.assertEqual(selected['evidence']['delta'],0.);self.assertEqual(selected['evidence']['ci95'],[0.,0.])

    def test_full_refit_models_lineage_and_cached_resume(self):
        import joblib
        f,y=data(240);raw,cats=native_frame(f);x=np.random.default_rng(19).normal(size=(240,8)).astype('float32')
        cfg=config(True);cfg.update(bags=[20,100],sampling_bags=2)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);(out/'design').mkdir();joblib.dump(raw,out/'native.joblib');dump(out/'native_columns.json',cats)
            train=dict(x=x[:180],x_raw=x[:180,:4],ids=np.arange(180),y=y[:180],offset=np.full(180,-1.,'float32'),offset_oof=np.full(180,-1.,'float32'))
            for stage in ['fit','full']:atomic_npz(out/f'design/{stage}_train.npz',**train)
            for stage,role,ix in [('fit','select',np.arange(180,210)),('fit','audit',np.arange(210,240)),('full','test',np.arange(180,240))]:
                atomic_npz(out/f'design/{stage}_{role}.npz',x=x[ix],x_raw=x[ix,:4],ids=ix,y=y[ix],offset=np.full(len(ix),-1.,'float32'))
            chosen=[]
            for name in ['cat_native','cat_encoded','lgb_raw','lgb_neg25_ipw']:
                spec=next(r for r in recipes() if r['name']==name);(out/'candidates'/name).mkdir(parents=True)
                chosen.append(dict(spec=spec,params=fixed_params(spec),rounds=4))
            refit(out,chosen,cfg)
            paths=list((out/'candidates').glob('*/full_predictions.npz'));before={str(p):digest(p) for p in paths}
            for p in paths:
                values=read(p);np.testing.assert_array_equal(values['ids'],np.arange(180,240));self.assertTrue(np.isfinite(values['score']).all())
            self.assertEqual(len(list((out/'candidates/lgb_neg25_ipw').glob('model_seed*_metadata.json'))),4)
            lineage=json.loads((out/'prediction_lineage.json').read_text());self.assertEqual(len(lineage['components']),8)
            refit(out,chosen,cfg);self.assertEqual(before,{str(p):digest(p) for p in paths})
            self.assertEqual(lineage,json.loads((out/'prediction_lineage.json').read_text()))

    def test_lgb_early_stopping_uses_only_competition_auc(self):
        rng=np.random.default_rng(98);x=rng.normal(size=(600,6));y=(x[:,0]+rng.normal(size=600)>.9).astype(int)
        cfg=config(True);spec=next(r for r in recipes() if r['name']=='lgb_oof')
        model,count=fit('lightgbm',fixed_params(spec),x[:400],y[:400],np.zeros(400),cfg,17,24,
                        valid=(x[400:],y[400:],np.zeros(200)))
        self.assertEqual(set(model.evals_result_['valid_0']),{'auc'})
        self.assertEqual(count,int(np.argmax(model.evals_result_['valid_0']['auc']))+1)


if __name__=='__main__':unittest.main(verbosity=2)
