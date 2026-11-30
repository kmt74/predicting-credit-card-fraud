import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from test_v10 import fixture as old_fixture
from s6e11_v11.core import defaults,recipes,splits,load
from s6e11_v11.features import KeyBank
from s6e11_v11.learners import Context,parameters
from s6e11_v11.ensemble import meta_fit,meta_predict,correction_gate,select


def fixture(out,n=400):
    _,frame,y,g,_,_=old_fixture(out,n);cfg=defaults(True);cfg.update(out=str(out),hardware='CPU')
    bank=KeyBank(frame,cfg);ctx=Context(bank,y,g,cfg,dict(xgb='cpu',cat='cpu',tabm='cpu'))
    return cfg,frame,y,g,bank,ctx


class Tests(unittest.TestCase):
    def test_defaults_are_own_only_without_forcing_neural_or_hard_zones(self):
        c=defaults(True);self.assertFalse(c['include_neural']);self.assertNotIn('hard',c['post_modes']);self.assertEqual(len(recipes(c)),14)
        c['include_neural']=True;self.assertEqual(len(recipes(c)),15)

    def test_hierarchical_encoding_excludes_apply_labels(self):
        with tempfile.TemporaryDirectory() as t:
            c,f,y,g,b,ctx=fixture(Path(t));a=np.arange(300);v=np.arange(300,400);yy=y.copy();yy[v]=1-yy[v]
            first=b.encode(a,v,y,'hier',50);second=b.encode(a,v,yy,'hier',50)
            np.testing.assert_array_equal(first,second);self.assertTrue(np.isfinite(first).all())
            self.assertGreater(first.shape[1],b.encode(a,v,y,'rich',50).shape[1])

    def test_teacher_crossfit_excludes_heldout_labels_and_keys_include_view(self):
        with tempfile.TemporaryDirectory() as t:
            c,f,y,g,b,ctx=fixture(Path(t));a=np.arange(300);v=np.arange(300,400);fixed=splits(a,y,g,2,8+59)
            held=a[fixed[0][1]];yy=y.copy();yy[held]=1-yy[held]
            c2=dict(c,out=str(Path(t)/'changed'));Path(c2['out']).mkdir();other=Context(b,yy,g,c2,ctx.hw)
            with patch('s6e11_v11.learners.splits',return_value=fixed):
                before,_=ctx.teacher(a,v,8,'rich');after,_=other.teacher(a,v,8,'rich')
            np.testing.assert_allclose(before[fixed[0][1]],after[fixed[0][1]],atol=1e-10)
            ctx.teacher(a,v,8,'exact');self.assertEqual(len(list((Path(t)/'teachers').glob('*/done.json'))),2)

    def test_residual_predictions_reapply_correct_teacher_margin(self):
        with tempfile.TemporaryDirectory() as t:
            c,f,y,g,b,ctx=fixture(Path(t));a=np.arange(300);v=np.arange(300,400)
            for name in ['lgb_residual_exact','lgb_residual_rich','xgb_residual_rich']:
                s=next(s for s in recipes(c) if s['name']==name);m,p,_,info=ctx.fit(a,v,s,parameters(s,c),3,4,False,Path(t)/name)
                _,x=ctx.design(a,v,s,3);_,base=ctx.teacher(a,v,3,s['teacher_view'])
                expected=m.predict(x,raw_score=True)+base if s['family']=='lgb' else m.predict(x,output_margin=True,base_margin=base)
                np.testing.assert_allclose(p,expected);self.assertEqual(info['teacher_view'],s['teacher_view'])

    def test_sparse_additive_is_sparse_and_transforms_fit_training_only(self):
        from scipy import sparse
        with tempfile.TemporaryDirectory() as t:
            c,f,y,g,b,ctx=fixture(Path(t));a=np.arange(300);v=np.arange(300,400);x,z,transform=b.sparse_design(a,v)
            self.assertTrue(sparse.issparse(x) and sparse.issparse(z));self.assertEqual(x.shape[1],z.shape[1])
            np.testing.assert_allclose(transform['imputer'].statistics_,np.nanmedian(b.continuous[a],axis=0))
            s=next(s for s in recipes(c) if s['family']=='sparse');_,pred,_,_=ctx.fit(a,v,s,parameters(s,c),3,1,False,Path(t)/'spline')
            self.assertTrue(np.isfinite(pred).all())

    def test_family_drop_and_bagged_weights(self):
        with tempfile.TemporaryDirectory() as t:
            c,f,y,g,b,ctx=fixture(Path(t));rng=np.random.default_rng(3);P=rng.normal(size=(400,3));families=np.array(['glm','lgb','cat'])
            m=meta_fit(P,y,families,dict(name='rank',exclude_family='cat'),c);before=meta_predict(m,P)
            Q=P.copy();Q[:,2]=rng.normal(100,10,400);np.testing.assert_array_equal(before,meta_predict(m,Q))
            m=meta_fit(P,y,families,dict(name='bagged_greedy'),c)
            self.assertAlmostEqual(m['weights'].sum(),1.);self.assertTrue((m['weights']>=0).all());self.assertEqual(len(m['bag_weights']),2)

    def test_null_correction_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            c,f,y,g,b,ctx=fixture(Path(t));base=np.arange(len(y),dtype=float)
            result=correction_gate(base,base,np.zeros(len(y),bool),y,g,c)
            self.assertFalse(result['accepted']);self.assertAlmostEqual(result['mean_delta'],0.)

    def test_optional_tabm_is_real_bounded_fp32_training(self):
        with tempfile.TemporaryDirectory() as t:
            c,f,y,g,b,ctx=fixture(Path(t));c['include_neural']=True
            s=next(s for s in recipes(c) if s['family']=='tabm')
            model,pred,count,_=ctx.fit(np.arange(300),np.arange(300,400),s,parameters(s,c),74,2,True,Path(t)/'tabm')
            self.assertTrue(np.isfinite(pred).all());self.assertGreater(count,0)
            self.assertEqual(model['model']['numerics']['precision'],'float32')

    def test_correction_with_one_positive_is_rejected_without_crashing(self):
        with tempfile.TemporaryDirectory() as t:
            c=defaults(True);c['out']=t;y=np.zeros(20,dtype=int);y[0]=1;score=np.arange(20,dtype=float)
            gate=correction_gate(score,score,np.zeros(20,bool),y,np.arange(20),c)
            self.assertFalse(gate['accepted']);self.assertIn('Insufficient',gate['reason'])

    def test_audit_labels_do_not_change_frozen_selection(self):
        with tempfile.TemporaryDirectory() as t:
            c,f,y,g,b,ctx=fixture(Path(t),500);rng=np.random.default_rng(8);P=rng.normal(size=(500,3))
            bank=dict(oof=P[:300],fold=P[300:],full=P[300:]+.01,ids=np.arange(300),
                names=np.array(['glm_joint_s50__s74','tree','cat']),families=np.array(['glm','lgb','cat']))
            roles=dict(dev=np.arange(300),select=np.arange(300,400),audit=np.arange(400,500));yy=y.copy();yy[400:]=1-yy[400:]
            before,_=select(bank,y,g,f,roles,c,Path(t)/'a');after,_=select(bank,yy,g,f,roles,c,Path(t)/'b');self.assertEqual(before,after)


if __name__=='__main__':unittest.main(verbosity=2)
