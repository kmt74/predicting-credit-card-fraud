"""Leakage, offsets, real estimators, checkpoint/replay and export contracts."""
import json,os,sys,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from s6e11_v10.core import defaults,recipes,splits,Paused,load,sha,read
from s6e11_v10.features import KeyBank,lexical,FLOATS,CATS,FLAGS
from s6e11_v10.learners import Context,parameters
from s6e11_v10.training import fit_task
from s6e11_v10.ensemble import select,inference,postprocess,meta_fit
from s6e11_v10.run import export,run
from s6e11_v10.trace import Trace,phase,event


def fixture(out,n=400):
    cfg=defaults(True);cfg.update(out=str(out),hardware='CPU',glm_max_iter=300,session_hours=1.,total_hours=2.)
    rng=np.random.default_rng(22);f=pd.DataFrame()
    for c in FLOATS:f[c]=[f'{x:.2f}' for x in rng.uniform(0,100,n)]
    for c in ['txn_count_last_24h','card_age_months','customer_age','cvv_retry_count','time_of_day_hour','day_of_week','prior_disputes']:f[c]=rng.integers(0,7,n).astype(str)
    for c in CATS:f[c]=rng.choice(['a','b','c'],n)
    for c in FLAGS:f[c]=rng.choice(['False','True'],n)
    y=(np.arange(n)%7==0).astype(int);groups=np.arange(n,dtype=np.uint64)
    bank=KeyBank(f,cfg);ctx=Context(bank,y,groups,cfg,dict(xgb='cpu',cat='cpu',tabm='cpu'))
    return cfg,f,y,groups,bank,ctx


class Tests(unittest.TestCase):
    def test_raw_precision_and_lexical_keys(self):
        a=lexical('100000000.19');b=lexical('100000000.20')
        self.assertEqual(a[7],'19');self.assertEqual(b[7],'20');self.assertEqual(a[3],'10')
        self.assertEqual(lexical('-0.03')[0],1);self.assertEqual(lexical('NaN')[7],'M')
        self.assertEqual(lexical('1.2300')[9],4)

    def test_encoder_excludes_apply_labels_and_unseen_has_prior(self):
        with tempfile.TemporaryDirectory() as t:
            cfg,f,y,g,b,c=fixture(Path(t));a=np.arange(300);v=np.arange(300,400)
            before=b.encode(a,v,y,'rich',50);yy=y.copy();yy[v]=1-yy[v]
            np.testing.assert_array_equal(before,b.encode(a,v,yy,'rich',50))
            j=b.names.index('exact::amount_usd');novel=v[~np.isin(b.codes[v,j],b.codes[a,j])]
            ex=b.encode(a,novel,y,'exact',50,False);k=list(b.original).index(j)
            self.assertTrue(len(novel)>0);np.testing.assert_allclose(ex[:,k],np.log(y[a].mean()/(1-y[a].mean())),rtol=1e-6)

    def test_inner_encoded_row_excludes_own_label(self):
        with tempfile.TemporaryDirectory() as t:
            cfg,f,y,g,b,c=fixture(Path(t));a=np.arange(300);v=np.arange(300,400);spec=recipes(cfg)[2]
            fixed=splits(a,y,g,2,3);hold=a[fixed[0][1]];yy=y.copy();yy[hold]=1-yy[hold]
            with patch('s6e11_v10.features.splits',return_value=fixed):
                x,_=b.design(a,v,y,g,spec,3);z,_=b.design(a,v,yy,g,spec,3)
            np.testing.assert_array_equal(x[fixed[0][1]],z[fixed[0][1]])

    def test_duplicate_groups_never_cross_folds(self):
        y=np.tile([0,1],40);g=np.repeat(np.arange(40),2);ix=np.arange(80)
        for a,b in splits(ix,y,g,4,5):self.assertFalse(np.intersect1d(g[a],g[b]).size)

    def test_real_residual_boosters_include_teacher_offset(self):
        with tempfile.TemporaryDirectory() as t:
            cfg,f,y,g,b,c=fixture(Path(t));a=np.arange(300);v=np.arange(300,400)
            for family in ['lgb','xgb']:
                spec=next(s for s in recipes(cfg) if s['family']==family and s['residual']);p=parameters(spec,cfg)
                model,pred,_,info=c.fit(a,v,spec,p,13,4,False,Path(t)/family)
                _,design=c.design(a,v,spec,13);_,offset=c.teacher(a,v,13)
                expected=model.predict(design,raw_score=True)+offset if family=='lgb' else model.predict(design,output_margin=True,base_margin=offset)
                np.testing.assert_allclose(pred,expected);self.assertTrue(info['offset_in_prediction'])
                self.assertFalse(info['validation_labels_used'])

    def test_real_native_cat_and_global_pairwise_auc_callback(self):
        with tempfile.TemporaryDirectory() as t:
            cfg,f,y,g,b,c=fixture(Path(t));a=np.arange(300);v=np.arange(300,400)
            for name in ['cat_native','cat_encoded','xgb_global_rank']:
                s=next(s for s in recipes(cfg) if s['name']==name)
                _,p,k,info=c.fit(a,v,s,parameters(s,cfg),7,5,True,Path(t)/name)
                self.assertTrue(np.isfinite(p).all());self.assertGreaterEqual(k,1);self.assertTrue(info['validation_labels_used'])

    def test_completed_fit_reused_and_corrupt_model_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            cfg,f,y,g,b,c=fixture(Path(t));s=recipes(cfg)[0];ch=dict(spec=s,params=parameters(s,cfg),rounds=1)
            folder=Path(t)/'fit';a=np.arange(300);v=np.arange(300,400)
            expected=fit_task(c,a,v,ch,1,folder)
            with patch.object(c,'fit',side_effect=AssertionError('should reuse')):np.testing.assert_array_equal(expected,fit_task(c,a,v,ch,1,folder))
            (folder/'model.joblib').write_bytes(b'broken')
            with self.assertRaisesRegex(AssertionError,'Corrupt'):fit_task(c,a,v,ch,1,folder)

    def test_tabm_pause_and_resume_matches_uninterrupted_training(self):
        from s6e11_v10.neural import train
        with tempfile.TemporaryDirectory() as t:
            cfg=defaults(True);cfg['out']=t;cfg['threads']=1;cfg['batch']=4
            rng=np.random.default_rng(9);a=rng.normal(size=(256,4)).astype('float32');b=a[:20].copy();y=(np.arange(256)%4==0).astype(int)
            spec=recipes(cfg)[-1];p=parameters(spec,cfg);folder=Path(t)/'paused'
            with patch('s6e11_v10.neural.check',side_effect=[None,None,Paused('test midbatch pause')]):
                with self.assertRaises(Paused):train(a,y,b,None,p,3,2,cfg,folder,'cpu')
            self.assertTrue((folder/'neural_last.pt').exists())
            import torch
            self.assertEqual(torch.load(folder/'neural_last.pt',weights_only=False)['state']['batch'],50)
            _,actual,_=train(a,y,b,None,p,3,2,cfg,folder,'cpu')
            _,expected,_=train(a,y,b,None,p,3,2,cfg,Path(t)/'fresh','cpu')
            np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=0)

    def test_selection_and_final_scores_do_not_depend_on_audit_labels(self):
        with tempfile.TemporaryDirectory() as t:
            cfg,f,y,g,b,c=fixture(Path(t),500);rng=np.random.default_rng(9)
            roles=dict(dev=np.arange(300),select=np.arange(300,400),audit=np.arange(400,500));P=rng.normal(size=(500,3))
            bank=dict(oof=P[:300],fold=P[300:],full=P[300:]+rng.normal(0,.03,(200,3)),ids=roles['dev'],
                names=np.array(['glm_joint_s50__s20','tree','neural']),families=np.array(['glm','lgb','tabm']))
            first,m1=select(bank,y,g,f,roles,cfg,Path(t)/'a');yy=y.copy();yy[roles['audit']]=1-yy[roles['audit']]
            second,m2=select(bank,yy,g,f,roles,cfg,Path(t)/'b');self.assertEqual(first,second)
            audit=dict(bank,fold=bank['fold'][100:],full=bank['full'][100:])
            np.testing.assert_array_equal(inference(audit,first,m1,f,roles['audit'])[0],inference(audit,second,m2,f,roles['audit'])[0])

    def test_full_original_ids_and_test_alignment(self):
        from s6e11_v10.data import read_data
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);cfg,f,y,g,b,c=fixture(out);comp=out/'competition';comp.mkdir()
            tr=f.iloc[:300].copy();tr.insert(0,'id',np.arange(10000,10300));tr['is_fraud']=y[:300]
            te=f.iloc[300:].copy();te.insert(0,'id',np.arange(20000,20100));sample=pd.DataFrame(dict(id=te.id[::-1],is_fraud=0))
            tr.to_csv(comp/'train.csv',index=False);te.to_csv(comp/'test.csv',index=False);sample.to_csv(comp/'sample_submission.csv',index=False)
            cfg.update(input_root=t,competition_root=str(comp));frame,yy,gg,roles,s,contract=read_data(cfg)
            self.assertEqual(frame.iloc[roles['test']].amount_usd.tolist(),te.amount_usd.tolist()[::-1])
            np.testing.assert_array_equal(read(out/'roles.npz')['train_ids'],tr.id.to_numpy())
            self.assertIn('no V4',contract['roles'])

    def test_export_rank_preserves_order_at_extreme_margins(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'s.csv';s=pd.DataFrame(dict(id=[7,5,9],is_fraud=0));m=export(p,s,np.array([1000.,1001.,-1000.]))
            actual=pd.read_csv(p);self.assertEqual(actual.id.tolist(),[7,5,9]);self.assertLess(actual.is_fraud[0],actual.is_fraud[1]);self.assertTrue(m['rank_roundtrip'])

    def test_debug_preserves_original_exception_and_pause_status(self):
        for exc,status in [(ValueError('original root cause'),'ERROR'),(Paused('budget'),'PAUSED')]:
            with tempfile.TemporaryDirectory() as t:
                before=sys.stdout
                with self.assertRaises(type(exc)):
                    with Trace(t,defaults(True)):
                        with phase('specific fit'):
                            event('DETAIL',seconds=12);raise exc
                self.assertIs(sys.stdout,before);d=load(Path(t)/'status.json');self.assertEqual(d['status'],status);self.assertEqual(d['phase'],'specific fit')
                self.assertIn(str(exc),(Path(t)/'last_error.txt').read_text())
                with zipfile.ZipFile(Path(t)/'debug_bundle.zip') as z:self.assertIn('status.json',z.namelist())


if __name__=='__main__':unittest.main(verbosity=2)
