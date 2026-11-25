import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from s6e11_long.config import config,recipes
from s6e11_long.features import FeatureBank,decimal_parts
from s6e11_long.learners import Context,default_params,normalized_C,sample
from s6e11_long.learners import logistic
from s6e11_long.training import fit_task,prune_design_arrays
from s6e11_long.training import pipeline
from s6e11_long.meta import pair_objective,pair_weights,auc_weights,fit_recipe,predict,wrapper
from s6e11_v6.features import FLOATS
from s6e11_v6.core import digest


def fixture(n=240):
    rng=np.random.default_rng(9)
    f=pd.DataFrame({c:np.round(rng.uniform(0,100,n),2).astype(str) for c in FLOATS})
    for c in ['txn_count_last_24h','card_age_months','customer_age','cvv_retry_count','time_of_day_hour','day_of_week','prior_disputes']:
        f[c]=(np.arange(n)%7).astype(str)
    for c in ['merchant_category','card_type','auth_method','channel','device_type']:
        f[c]=np.array(['a','b','c'])[np.arange(n)%3]
    for c in ['is_foreign_transaction','is_new_merchant','used_vpn','ip_country_mismatch','billing_shipping_mismatch','is_ai_generated_scam_attempt']:
        f[c]=(np.arange(n)%2).astype(str)
    return f,(np.arange(n)%4==0).astype(int)


class LongTests(unittest.TestCase):
    def test_precision_missing_and_hierarchy_holdout_labels(self):
        self.assertEqual(decimal_parts('123.456789')[0],'123.456789')
        self.assertEqual(decimal_parts('-0.00100')[5],1);self.assertEqual(decimal_parts('')[0],'__MISSING__')
        f,y=fixture();f.loc[0,'amount_usd']='123.456789';bank=FeatureBank(f,config(True))
        self.assertEqual(bank.precision['amount_usd'],6)
        a=np.arange(180);b=np.arange(180,240);changed=y.copy();changed[b]=1-changed[b]
        p=default_params(recipes()[1],True)
        np.testing.assert_array_equal(bank.stats(a,b,y,p),bank.stats(a,b,changed,p))
        # The prior and every pooled parent exclude each held-out group.
        changed=y.copy();changed[0]=1-changed[0]
        np.testing.assert_array_equal(bank.stats(np.arange(1,240),np.array([0]),y,p),bank.stats(np.arange(1,240),np.array([0]),changed,p))

    def test_sparse_view_is_sparse_unknown_safe_and_train_only(self):
        f,y=fixture();bank=FeatureBank(f,config(True));p=default_params(recipes()[2],True)
        a,b,state=bank.sparse_design(np.arange(180),np.arange(180,240),p)
        self.assertTrue(sparse.isspmatrix_csr(a));self.assertEqual(a.shape[1],b.shape[1]);self.assertTrue(np.isfinite(b.data).all())
        old=state['spline'].bsplines_[0].t.copy();bank.continuous[180:]+=100000
        _,_,new=bank.sparse_design(np.arange(180),np.arange(180,240),p)
        np.testing.assert_array_equal(old,new['spline'].bsplines_[0].t)

    def test_normalized_lambda_duplicate_invariance(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(200,5));y=np.arange(200)%3==0
        with threadpool_limits(2):
            a=LogisticRegression(C=.3,solver='newton-cholesky',tol=1e-10).fit(x,y)
            b=LogisticRegression(C=normalized_C(.3,400,200),solver='newton-cholesky',tol=1e-10).fit(np.tile(x,(2,1)),np.tile(y,2))
        np.testing.assert_allclose(a.coef_,b.coef_,atol=1e-8)

    def test_sampling_coverage_ipw_and_matched_random_expectation(self):
        y=np.r_[np.ones(40,int),np.zeros(1000,int)];teacher=np.arange(len(y),dtype=float)
        hard=next(r for r in recipes() if r['hard']);control=next(r for r in recipes() if r['name']=='M3_random_matched_ipw')
        ix,w,shift,info=sample(y,hard,17,teacher)
        self.assertTrue(set(range(40))<=set(ix));self.assertTrue(set(np.arange(940,1040))<=set(ix));self.assertEqual(shift,0.)
        _,w2,_,info2=sample(y,control,17,teacher);self.assertAlmostEqual(info2['min_inclusion_probability'],.28)
        self.assertTrue(np.isfinite(w).all() and np.isfinite(w2).all())

    def test_pairwise_gradient_simplex_and_zero_anchor_floor(self):
        rng=np.random.default_rng(4);d=rng.normal(size=(100,4));w=np.array([.4,.2,.1,.3]);center=np.array([1.,0,0,0])
        value,grad=pair_objective(w,d,.5,.01,center);eps=1e-6
        numeric=np.array([(pair_objective(w+np.eye(4)[j]*eps,d,.5,.01,center)[0]-pair_objective(w-np.eye(4)[j]*eps,d,.5,.01,center)[0])/(2*eps) for j in range(4)])
        np.testing.assert_allclose(grad,numeric,atol=1e-7)
        y=np.arange(100)%2;z=np.column_stack([rng.normal(size=100),y+rng.normal(0,.01,100)])
        a=auc_weights(z,y,0);self.assertEqual(a[0],0.)
        a=pair_weights(z,y,config(True),1.,.01,0.);self.assertAlmostEqual(a.sum(),1.);self.assertTrue(np.all(a>=0))

    def test_all_native_boosters_and_ranker_on_cpu(self):
        f,y=fixture();cfg=config(True);bank=FeatureBank(f,cfg)
        with tempfile.TemporaryDirectory() as tmp:
            ctx=Context(bank,y,tmp,cfg,dict(cat='cpu',xgb='cpu'),180)
            for name in ['M3_residual','M4_native','M5_bce','M6_rank','M7_ebm']:
                spec=next(r for r in recipes() if r['name']==name);p=default_params(spec,True)
                if spec['family']=='M7':p['interactions']=2
                m,score,count,info=ctx.fit(np.arange(180),np.arange(180,240),spec,p,17,6,True)
                self.assertEqual(score.shape,(60,));self.assertTrue(np.isfinite(score).all());self.assertGreater(count,0)
                if spec['family']=='M3':self.assertEqual(set(m.evals_result_['valid_0']),{'auc'})
                if spec['family']=='M6':self.assertAlmostEqual(roc_auc_score(y[180:],score),float(m.evals_result()['validation_0']['roc_auc_score'][count-1]),places=5)

    def test_cached_refit_resume_eviction_and_corruption_detection(self):
        f,y=fixture();cfg=config(True);bank=FeatureBank(f,cfg);spec=next(r for r in recipes() if r['name']=='M3_raw')
        choice=dict(spec=spec,params=default_params(spec,True),rounds=4)
        with tempfile.TemporaryDirectory() as tmp:
            ctx=Context(bank,y,tmp,cfg,dict(cat='cpu',xgb='cpu'),180);out=Path(tmp)/'fit'
            a=fit_task(ctx,np.arange(180),np.arange(180,240),choice,20,out);prune_design_arrays(ctx)
            b=fit_task(ctx,np.arange(180),np.arange(180,240),choice,20,out);np.testing.assert_array_equal(a,b)
            # Completed prediction hash prevents silent resume on a damaged artifact.
            path=out/'prediction.npz';path.write_bytes(path.read_bytes()+b'corrupt')
            with self.assertRaises(AssertionError):fit_task(ctx,np.arange(180),np.arange(180,240),choice,20,out)

    def test_wrapper_preserves_anchor_on_single_stream_and_freezes_before_audit(self):
        cfg=config(True);rng=np.random.default_rng(8);y=np.arange(80)%2;S=rng.normal(size=(80,1));A=rng.normal(size=(30,1));ya=np.arange(30)%2
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);result=wrapper(S,A,y,ya,np.arange(80),cfg,out)
            self.assertFalse(result['accepted']);self.assertEqual(result['delta'],0.)
            frozen=digest(out/'wrapper/frozen.json');(out/'audit_report.json').unlink()
            result=wrapper(S,A,y,ya,np.arange(80),cfg,out)
            self.assertTrue((out/'audit_report.json').exists());self.assertEqual(frozen,digest(out/'wrapper/frozen.json'))

    def test_whole_pipeline_external_label_perturbation(self):
        f,y=fixture(320);cfg=config(True);bank=FeatureBank(f,cfg);changed=y.copy();changed[240:]=1-changed[240:]
        library=dict(recipes=[recipes()[0]],model_seeds=[20])
        with tempfile.TemporaryDirectory() as tmp:
            a=Context(bank,y,Path(tmp)/'a',cfg,dict(cat='cpu',xgb='cpu'),240)
            b=Context(bank,changed,Path(tmp)/'b',cfg,dict(cat='cpu',xgb='cpu'),240)
            p=pipeline(a,np.arange(240),np.arange(240,320),library,Path(tmp)/'a/pipeline')
            q=pipeline(b,np.arange(240),np.arange(240,320),library,Path(tmp)/'b/pipeline')
            for field in ['full','fold','half']:np.testing.assert_allclose(p[field],q[field],atol=1e-10,rtol=0.)

    def test_sparse_ridge_fit_converges_and_exports_margin(self):
        f,y=fixture();cfg=config(True);bank=FeatureBank(f,cfg)
        with tempfile.TemporaryDirectory() as tmp:
            ctx=Context(bank,y,tmp,cfg,dict(cat='cpu',xgb='cpu'),180);spec=recipes()[2]
            m,p,_,_=ctx.fit(np.arange(180),np.arange(180,240),spec,default_params(spec,True),20,5,True)
            self.assertEqual(m.solver,'lbfgs');self.assertTrue(np.isfinite(p).all())

    def test_dense_solver_retry_keeps_objective_and_requires_convergence(self):
        rng=np.random.default_rng(41);x=rng.normal(size=(200,6));y=np.arange(200)%4==0;cfg=config(True)
        real=LogisticRegression
        def factory(**kw):
            model=real(**kw)
            if kw['solver']=='newton-cholesky':
                model.n_iter_=np.array([kw['max_iter']]);model.fit=lambda x,y:model
            return model
        with patch('s6e11_long.learners.LogisticRegression',side_effect=factory):
            model=logistic(x,y,dict(C_ref=.3,normalized=False),cfg,200)
        self.assertEqual(model.solver,'lbfgs');self.assertEqual(model.C,.3)
        self.assertLess(model.n_iter_.max(),model.max_iter);self.assertTrue(np.isfinite(model.decision_function(x)).all())


if __name__=='__main__':unittest.main(verbosity=2)
