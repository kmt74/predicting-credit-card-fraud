"""Leakage, offsets, real estimators, checkpoint/replay and export contracts."""
import json,os,sys,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from s6e11_v10.core import defaults,recipes,splits,Paused,load,sha,read,dump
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
    def discovery(self):
        import ast
        nb=load(ROOT/'notebooks/v10_fresh_train_full_ensemble_no_llm.ipynb')
        setup=next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
        function=next(n for n in ast.parse(setup).body if isinstance(n,ast.FunctionDef) and n.name=='find_resume_output')
        namespace={'Path':Path,'json':json}
        exec(compile(ast.Module(body=[function],type_ignores=[]),'delivered_notebook_setup','exec'),namespace)
        return namespace['find_resume_output']

    def resume_folder(self,folder,complete=True):
        dump(folder/'run_contract.json',dict(config=dict(revision='v10-fresh-1.1',model_seeds=[74])))
        if complete:(folder/'roles.npz').touch()
        return folder.resolve()

    def test_discovery_ignores_extracted_debug_bundle_like_kaggle_log(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);owner=self.resume_folder(root/'input/datasets/khcminhtin/s6e11-v10-1-resume-input/v10_run')
            debug=self.resume_folder(owner/'debug_bundle',False)
            selected,ignored=self.discovery()(root/'input',root/'working')
            self.assertEqual(selected,owner);self.assertEqual(ignored,[debug])

    def test_discovery_nested_complete_snapshot_does_not_shadow_owner(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);owner=self.resume_folder(root/'input/dataset/v10_run');debug=self.resume_folder(owner/'debug_bundle')
            selected,ignored=self.discovery()(root/'input',root/'working')
            self.assertEqual(selected,owner);self.assertIn(debug,ignored)

    def test_discovery_preserves_real_ambiguity_and_accepts_explicit_choice(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.resume_folder(root/'input/one/v10_run');second=self.resume_folder(root/'input/two/v10_run')
            with self.assertRaisesRegex(AssertionError,'Multiple complete'):self.discovery()(root/'input',root/'working')
            self.assertEqual(self.discovery()(root/'input',root/'working',second)[0],second)

    def test_discovery_reuses_working_output_before_scanning_inputs(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);working=self.resume_folder(root/'working');self.resume_folder(root/'input/one');second=self.resume_folder(root/'input/two')
            self.assertEqual(self.discovery()(root/'input',working)[0],working)
            self.assertEqual(self.discovery()(root/'input',working,second)[0],second)

    def test_debug_only_input_and_explicit_debug_fail_without_starting_fresh(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);debug=self.resume_folder(root/'input/dataset/debug_bundle',False)
            with self.assertRaisesRegex(ValueError,'Only incomplete/debug'):self.discovery()(root/'input',root/'working')
            with self.assertRaisesRegex(AssertionError,'complete V10 output'):self.discovery()(root/'input',root/'working',debug)

    def test_discovery_no_prior_output_starts_a_new_run(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'input').mkdir()
            self.assertEqual(self.discovery()(root/'input',root/'working'),(None,[]))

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

    def test_tabm_fp16_overflow_reproducer_and_fp32_bounded_fix(self):
        import torch
        from s6e11_v10.neural import model_for,forward,predict
        rng=np.random.default_rng(1);a=rng.uniform(-1,1,(100,4)).astype('float32')
        p=parameters(recipes(defaults(True))[-1],defaults(True));torch.manual_seed(2)
        model=model_for(a,p);b=np.full((10,4),1e20,dtype='float32');model.eval()
        with torch.no_grad(),torch.autocast('cpu',dtype=torch.float16):
            old=model(torch.from_numpy(b))
            actual=forward(model,torch.from_numpy(b))
        self.assertFalse(torch.isfinite(old).all());self.assertTrue(torch.isfinite(actual).all())
        expected=forward(model,torch.from_numpy(np.clip(b,model._v10_lower.numpy(),model._v10_upper.numpy())))
        torch.testing.assert_close(actual,expected)
        self.assertTrue(np.isfinite(predict(model,b,torch.device('cpu'),4)).all())

    def test_tabm_constant_and_nearly_constant_bins_stay_finite(self):
        from s6e11_v10.neural import model_for
        a=np.column_stack([np.zeros(100),np.full(100,.125),np.linspace(0,1e-8,100)]).astype('float32')
        p=parameters(recipes(defaults(True))[-1],defaults(True));m=model_for(a,p)
        for bins in m._v10_bins:
            self.assertTrue(np.isfinite(bins.numpy()).all());self.assertTrue((np.diff(bins.numpy())>=1e-4).all())

    def test_tabm_rejects_nan_inputs_instead_of_fabricating_scores(self):
        from s6e11_v10.neural import train
        with tempfile.TemporaryDirectory() as t:
            cfg=defaults(True);cfg['out']=t;a=np.zeros((16,2),dtype='float32');b=a.copy();b[0,0]=np.nan
            p=parameters(recipes(cfg)[-1],cfg)
            with self.assertRaisesRegex(FloatingPointError,'apply design'):
                train(a,np.arange(16)%2,b,None,p,1,1,cfg,Path(t)/'bad','cpu')

    def legacy_fixture(self,out):
        from s6e11_v10.recovery import LEGACY_SOURCE
        cfg=defaults(True);cfg['revision']='v10-fresh-1.0';cfg['model_seeds']=[74]
        old=dict(config=cfg,source=dict(LEGACY_SOURCE),data={'hash':'original'},versions={'xgboost':'same'},python=[3,13])
        new=dict(old,config=dict(cfg,revision='v10-fresh-1.1'),source=dict(LEGACY_SOURCE,**{'neural.py':'new','core.py':'new','run.py':'new','recovery.py':'new'}))
        for spec in recipes(cfg):
            folder=out/'development/hpo'/spec['name']
            if spec['family']=='tabm':dump(folder/'trial_0.json',dict(status='FAILED',error="ValueError('Input contains NaN.')"))
            else:dump(folder/'chosen.json',dict(spec=spec,params=parameters(spec,cfg),rounds=7,inner_auc=.95))
        dump(out/'run_contract.json',old);return old,new

    def test_legacy_recovery_keeps_all_13_completed_choices_and_seed(self):
        from s6e11_v10.recovery import upgrade
        from s6e11_v10.training import tune
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);old,new=self.legacy_fixture(out)
            before={p.relative_to(out).as_posix():sha(p) for p in out.glob('development/hpo/*/chosen.json')}
            report=upgrade(out,old,new);self.assertEqual(report['retained_count'],13);self.assertEqual(report['model_seeds'],[74])
            self.assertEqual(before,{p.relative_to(out).as_posix():sha(p) for p in out.glob('development/hpo/*/chosen.json')})
            self.assertEqual(load(out/'run_contract.json'),new);self.assertFalse((out/'development/hpo/tabm_encoded').exists())
            self.assertTrue((out/'recovery/v10_1/failed_tabm_trials/trial_0.json').exists())
            for folder in (out/'development/hpo').iterdir():
                with patch('s6e11_v10.training.splits',side_effect=AssertionError('HPO must be reused')):
                    self.assertEqual(tune(None,None,None,folder),load(folder/'chosen.json'))

    def test_recovery_rejects_changed_source_seed_or_data_without_mutation(self):
        from s6e11_v10.recovery import upgrade
        import copy
        for which in ['seed','source','data']:
            with tempfile.TemporaryDirectory() as t:
                out=Path(t);old,new=self.legacy_fixture(out);bad=copy.deepcopy(new)
                if which=='seed':bad['config']['model_seeds']=[20]
                elif which=='source':bad['source']['learners.py']='different'
                else:bad['data']['hash']='different'
                before=sha(out/'run_contract.json')
                with self.assertRaises(AssertionError):upgrade(out,old,bad)
                self.assertEqual(before,sha(out/'run_contract.json'));self.assertTrue((out/'development/hpo/tabm_encoded/trial_0.json').exists())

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
