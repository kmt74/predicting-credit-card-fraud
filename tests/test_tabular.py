import importlib.util,json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from scipy.special import expit,logit
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from s6e11_tabular.common import defaults,Paused,load,read_npz
from s6e11_tabular.data import NUM,view,Encoder,decimal_fields,find_root,read_data
from s6e11_tabular.foundation import context_indices,correct_prior,positive_column,infer,LocalFoundation
from s6e11_tabular.neural import candidates,train


def fixture(n=240):
    rng=np.random.default_rng(4);f=pd.DataFrame({c:np.round(rng.uniform(0,100,n),2).astype(str) for c in NUM})
    f['time_of_day_hour']=(np.arange(n)%24).astype(str);f['day_of_week']=(np.arange(n)%7).astype(str)
    for c in ['merchant_category','card_type','auth_method','channel','device_type']:f[c]=np.array(['a','b','c'])[np.arange(n)%3]
    for c in ['is_foreign_transaction','is_new_merchant','used_vpn','ip_country_mismatch','billing_shipping_mismatch','is_ai_generated_scam_attempt']:f[c]=(np.arange(n)%2).astype(str)
    return f,(np.arange(n)%10==0).astype(int)


class Tests(unittest.TestCase):
    def test_precision_fields_before_float32_and_missing(self):
        self.assertEqual(decimal_fields('12.3400'),(34,4,2));self.assertEqual(decimal_fields('-12.34'),(34,2,2))
        self.assertEqual(decimal_fields('NaN'),(-1,-1,-1));self.assertEqual(decimal_fields('1e-3'),(0,3,0))
        f,y=fixture(20);z=view(f,True);self.assertIn('amount_usd__cent',z);self.assertNotIn('is_fraud',z)

    def test_encoder_unknown_categories_and_train_only_quantiles(self):
        f,y=fixture();z=view(f);encoder=Encoder().fit(z.iloc[:180]);old=encoder.quantile.quantiles_.copy()
        changed=z.iloc[180:].copy();changed.loc[:,'merchant_category']='UNSEEN';changed.loc[:,'amount_usd']=1e20
        a,c=encoder.transform(changed);self.assertTrue(np.isfinite(a).all());self.assertTrue((c[:,encoder.cat.index('merchant_category')]==0).all())
        np.testing.assert_array_equal(encoder.quantile.quantiles_,old)

    def test_context_all_positive_natural_prior_and_label_exclusion(self):
        f,y=fixture(1000);train_ix=np.arange(800);a=context_indices(train_ix,y,200,7)
        self.assertTrue(set(train_ix[y[train_ix]==1])<=set(a));self.assertFalse(set(a)&set(range(800,1000)))
        changed=y.copy();changed[800:]=1-changed[800:]
        np.testing.assert_array_equal(a,context_indices(train_ix,changed,200,7))
        natural=context_indices(train_ix,y,200,7,'natural');self.assertEqual(int(y[natural].sum()),20)
        with self.assertRaises(ValueError):context_indices(train_ix,y,20,7)

    def test_prior_correction_and_explicit_probability_mapping(self):
        p=np.array([.01,.1,.5]);q=correct_prior(p,.2,.02)
        np.testing.assert_allclose(logit(q)-logit(p),logit(.02)-logit(.2))
        raw=np.array([[.9,.1],[.8,.2]])
        np.testing.assert_array_equal(positive_column(raw,[1,0]),raw[:,0])
        # All predictions can be non-fraud, but the positive column still exists.
        np.testing.assert_array_equal(positive_column(raw,[0,1]),raw[:,1])

    def test_complete_parent_resolution_and_independent_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'v4';(p/'debug_bundle').mkdir(parents=True);files=['oof_fit_v4.csv','select_predictions.csv','audit_predictions.csv']
            for n in files:(p/n).write_text('main');(p/'debug_bundle'/n).write_text('copy')
            self.assertEqual(find_root(tmp,files),p)
            second=Path(tmp)/'other';second.mkdir()
            for n in files:(second/n).write_text('other')
            with self.assertRaises(ValueError):find_root(tmp,files)

    def test_full_role_loader_primary_files_and_reversed_sample_ids(self):
        f,y=fixture(240)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);comp=root/'competition';base=root/'v4';comp.mkdir();(base/'debug_bundle').mkdir(parents=True)
            tr=f.iloc[:200].copy();tr.insert(0,'id',np.arange(200));tr['is_fraud']=y[:200]
            te=f.iloc[200:].copy();te.insert(0,'id',np.arange(1000,1040));sample=pd.DataFrame({'id':np.arange(1000,1040)[::-1],'is_fraud':0.})
            tr.to_csv(comp/'train.csv',index=False);te.to_csv(comp/'test.csv',index=False);sample.to_csv(comp/'sample_submission.csv',index=False)
            for name,ix in [('oof_fit_v4.csv',np.arange(120)),('select_predictions.csv',np.arange(120,160)),('audit_predictions.csv',np.arange(160,200))]:
                tr.iloc[ix][['id','is_fraud']].to_csv(base/name,index=False)
                tr.iloc[:2][['id','is_fraud']].to_csv(base/'debug_bundle'/name,index=False)
            cfg=defaults(True);cfg.update(competition_root=str(comp),baseline_root=str(base))
            frame,target,ids,result,groups,roles,record=read_data(cfg)
            self.assertEqual(len(roles['fit']),120);np.testing.assert_array_equal(result.id,sample.id)
            self.assertEqual(float(frame.iloc[200].amount_usd),float(te.iloc[-1].amount_usd))

    def test_three_scratch_architectures_train_and_holdout_labels_excluded(self):
        f,y=fixture();z=view(f);torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            cfg=defaults(True);cfg.update(out=tmp,epochs=1)
            for family in ['tabm_ple','tabm_periodic','ft_transformer']:
                p=candidates(family,cfg)[0];a=np.arange(160);b=np.arange(160,240)
                score,record=train(family,z,y,a,b,p,1,20,cfg,Path(tmp)/family)
                self.assertTrue(np.isfinite(score).all());self.assertTrue(((score>0)&(score<1)).all())
                changed=y.copy();changed[160:]=1-changed[160:]
                other,_=train(family,z,changed,a,b,p,1,20,cfg,Path(tmp)/(family+'_changed'))
                np.testing.assert_allclose(score,other,atol=1e-8,rtol=0)

    def test_neural_checkpoint_pause_resume_prediction_equality(self):
        f,y=fixture();z=view(f);family='ft_transformer';a=np.arange(160);b=np.arange(160,240)
        with tempfile.TemporaryDirectory() as tmp:
            cfg=defaults(True);cfg.update(out=tmp,epochs=2);p=candidates(family,cfg)[0];calls=[0]
            def check_pause(cfg):
                calls[0]+=1
                if calls[0]>=4:raise Paused('test interruption after epoch1')
            with patch('s6e11_tabular.neural.check',side_effect=check_pause):
                with self.assertRaises(Paused):train(family,z,y,a,b,p,2,20,cfg,Path(tmp)/'resumed')
            self.assertTrue((Path(tmp)/'resumed/last.pt').exists())
            resumed,_=train(family,z,y,a,b,p,2,20,cfg,Path(tmp)/'resumed')
            fresh,_=train(family,z,y,a,b,p,2,20,cfg,Path(tmp)/'fresh')
            np.testing.assert_allclose(resumed,fresh,atol=1e-8,rtol=0)

    def test_query_batch_resume_and_corrupt_prediction_rejection(self):
        class Backend:
            family='test';device='cpu';calls=0
            def fit(self,x,y,seed):pass
            def predict(self,x):self.calls+=1;return np.linspace(.01,.2,len(x))
            def release_context(self):pass
        f,y=fixture();z=view(f,False);a=np.arange(160);b=np.arange(160,240);backend=Backend()
        with tempfile.TemporaryDirectory() as tmp:
            cfg=defaults(True);cfg.update(out=tmp,query_batch=20);p=dict(context=64,policy='all_positive',view='raw')
            first,_=infer(backend,z,y,a,b,p,20,cfg,Path(tmp));self.assertEqual(backend.calls,4)
            (Path(tmp)/'done.json').unlink();second,_=infer(backend,z,y,a,b,p,20,cfg,Path(tmp))
            np.testing.assert_array_equal(first,second);self.assertEqual(backend.calls,4)
            (Path(tmp)/'prediction.npz').write_bytes(b'corrupt')
            with self.assertRaises(AssertionError):infer(backend,z,y,a,b,p,20,cfg,Path(tmp))

    def test_real_tabh2o_local_adapter_with_tiny_random_architecture(self):
        # API/runtime test only. Random weights are NOT pretrained quality evidence.
        from h2ofm.tabh2o._model.config import TabH2OConfig
        from h2ofm.tabh2o._model.model import TabH2OModel
        from safetensors.torch import save_file
        from dataclasses import asdict
        f,y=fixture(40);z=view(f,False)
        with tempfile.TemporaryDirectory() as tmp:
            c=TabH2OConfig(max_classes=2,num_quantiles=3,embed_dim=16,ff_factor=2,col_num_blocks=1,col_nhead=2,
                col_num_inds=4,col_feature_group_size=2,row_num_blocks=1,row_nhead=2,row_num_cls=2,icl_num_blocks=1,icl_nhead=2)
            model=TabH2OModel(c)
            # Inference-only constructors deliberately leave some tensors empty;
            # a synthetic test checkpoint must initialize every parameter itself.
            with torch.no_grad():
                for parameter in model.parameters():parameter.normal_(0,.02)
            save_file(model.state_dict(),str(Path(tmp)/'model.safetensors'))
            (Path(tmp)/'config.json').write_text(json.dumps(dict(model_type='tabh2o',**asdict(c))))
            cfg=defaults(True);cfg['tabh2o_dir']=tmp;adapter=LocalFoundation('tabh2o',cfg)
            adapter.fit(z.iloc[:30],y[:30],20);score=adapter.predict(z.iloc[30:]);self.assertEqual(score.shape,(10,));self.assertTrue(np.isfinite(score).all())

    @unittest.skipUnless(os.environ.get('TABICL_TEST_CHECKPOINT'),'Set TABICL_TEST_CHECKPOINT for real pretrained inference test')
    def test_real_tabicl_v2_pretrained_local_inference(self):
        f,y=fixture(80);z=view(f,False);cfg=defaults(True);cfg['tabicl_checkpoint']=os.environ['TABICL_TEST_CHECKPOINT']
        adapter=LocalFoundation('tabicl',cfg);adapter.fit(z.iloc[:60],y[:60],20)
        score=adapter.predict(z.iloc[60:]);self.assertEqual(score.shape,(20,));self.assertTrue(np.isfinite(score).all());adapter.release_context()


if __name__=='__main__':unittest.main(verbosity=2)
