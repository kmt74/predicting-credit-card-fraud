import ast
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from s6e11_v6.core import config,Paused
from s6e11_v6.features import KeyBank
from s6e11_v6.models import make_model
from s6e11_v6.neural import predict,train
from s6e11_v6.blend import fit_auc,fit_residual,apply,select


def toy_frame(n=120):
    from s6e11_v6.features import FLOATS
    rng=np.random.default_rng(81)
    d={name:np.round(rng.uniform(0,200,n),2).astype(str) for name in FLOATS}
    for name in ['merchant_category','channel','auth_method','device_type','is_foreign_transaction',
                 'ip_country_mismatch','is_new_merchant','day_of_week','time_of_day_hour',
                 'txn_count_last_24h','card_type','used_vpn','billing_shipping_mismatch']:
        d[name]=np.array(['a','b','c'])[np.arange(n)%3]
    return pd.DataFrame(d)


class V6Tests(unittest.TestCase):
    def test_no_llm_or_network_model_loading(self):
        forbidden={'transformers','tokenizers','openai','anthropic','litellm','huggingface_hub','tabpfn','requests','urllib'}
        for p in (ROOT/'src/s6e11_v6').glob('*.py'):
            for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
                if isinstance(node,ast.Import):self.assertFalse({a.name.split('.')[0] for a in node.names}&forbidden)
                if isinstance(node,ast.ImportFrom):self.assertNotIn((node.module or '').split('.')[0],forbidden)
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):self.assertNotIn(node.func.attr,['from_pretrained','load_state_dict_from_url'])

    def test_encoding_excludes_own_label_and_entire_apply_labels(self):
        cfg=config(True);f=toy_frame();bank=KeyBank(f,cfg)
        y=np.arange(len(f))%2;fit=np.arange(80);ap=np.arange(80,120)
        a,b,_=bank.design(fit,ap,y,10,17)
        flipped=y.copy();flipped[ap]=1-flipped[ap]
        aa,bb,_=bank.design(fit,ap,flipped,10,17)
        np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(b,bb)
        # Compare raw encodings: scaler/GLM are legitimately trained from all FIT labels.
        splits=list(__import__('sklearn.model_selection',fromlist=['KFold']).KFold(2,shuffle=True,random_state=17).split(fit))
        tr,va=next((x,z) for x,z in splits if 0 in z)
        changed=y.copy();changed[0]=1-changed[0]
        np.testing.assert_array_equal(bank.encode(fit[tr],fit[va],y,10),bank.encode(fit[tr],fit[va],changed,10))

    def test_numeric_characters_are_canonical_not_float32_artifacts(self):
        f=toy_frame(12);f.loc[0,'amount_usd']='123456.78';f.loc[1,'amount_usd']='0.8';f.loc[2,'amount_usd']='0.80'
        bank=KeyBank(f,config(True));np.testing.assert_array_equal(bank.chars[1,0],bank.chars[2,0])
        self.assertTrue((bank.chars<14).all());self.assertIn(13,bank.chars[0,0])

    def test_official_tabm_and_numeric_cnn_start_at_glm_and_train(self):
        cfg=config(True);p=dict(width=32,blocks=2,dropout=.1,channels=8,lr=.001,weight_decay=.001)
        x=torch.randn(24,9);chars=torch.randint(0,14,(24,6,20));z=torch.randn(24)
        for arch in ['tabm','cnn']:
            model=make_model(9,p,arch,cfg);score=model(x,chars,z)
            np.testing.assert_allclose(score.detach().numpy(),np.broadcast_to(z.numpy()[:,None],score.shape) if score.ndim==2 else z.numpy(),rtol=0,atol=0)
            loss=score.square().mean();loss.backward()
            self.assertTrue(any(v.grad is not None and v.grad.abs().sum()>0 for v in model.parameters()))

    def test_best_epoch_recorded_before_minimum_stopping_epoch(self):
        cfg=dict(config(True),nn_min_epochs=3,nn_epochs=3)
        p=dict(width=16,blocks=2,dropout=.1,channels=4,lr=.001,weight_decay=.001)
        rng=np.random.default_rng(9);x=rng.normal(size=(80,6)).astype('float32');y=np.arange(80)%2
        chars=np.zeros((80,6,20),np.uint8);z=np.zeros(80,np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            # baseline=.5, epoch1=.9, later=.7. Best must remain epoch1.
            with patch('s6e11_v6.neural.roc_auc_score',side_effect=[.5,.9,.85,.7,.65,.6,.55]):
                _,state=train(x,y,chars,z,p,'cnn',cfg,tmp,17,3,valid=(x,y,chars,z))
            self.assertEqual(state['best_epoch'],1);self.assertEqual(state['best_auc'],.9)

    def test_direct_auc_weights_and_strict_rejection(self):
        rng=np.random.default_rng(3);y=rng.integers(0,2,500)
        base=(y*2-1)*2+rng.normal(size=len(y));z=np.column_stack([base,rng.normal(size=len(y)),rng.normal(size=len(y))])
        spec=fit_auc(z,y,'logit');w=np.array(spec['weights'])
        self.assertAlmostEqual(w.sum(),1);self.assertTrue((w>=0).all());self.assertGreaterEqual(w[0],.5)
        cfg=config(True);cfg['promotion_delta']=1.
        result=select(z,y,np.arange(len(y)),cfg)
        self.assertFalse(result['accepted']);self.assertEqual(result['selected'],dict(kind='single',index=0))

    def test_anchor_residual_meta_serialization(self):
        rng=np.random.default_rng(13);y=rng.integers(0,2,400)
        z=np.column_stack([rng.normal(size=len(y)),y+rng.normal(size=len(y)),rng.normal(size=len(y))])
        spec=fit_residual(z,y,'logit',.01)
        a=apply(z,z,spec);b=apply(z,z,json.loads(json.dumps(spec)))
        np.testing.assert_array_equal(a,b);self.assertTrue(np.isfinite(a).all())

    def test_glm_offset_applied_exactly_once_in_each_booster(self):
        from s6e11_v6.trees import fit,predict
        from interpret.glassbox import ExplainableBoostingClassifier
        rng=np.random.default_rng(5);x=rng.normal(size=(160,6)).astype('float32');y=(x[:,0]>0).astype(int)
        z=np.full(len(y),-.7,np.float32);cfg=config(True)
        for family,params in [('lightgbm',dict(num_leaves=4,min_child_samples=10)),
                              ('xgboost',dict(max_depth=2)),('catboost',dict(depth=2))]:
            model,_=fit(family,params,x,y,z,cfg,17,4)
            a=predict(family,model,x,z);b=predict(family,model,x,z+1.)
            np.testing.assert_allclose(b-a,1.,atol=1e-6,err_msg=family)
        model=ExplainableBoostingClassifier(interactions=0,outer_bags=1,max_rounds=3,n_jobs=1,
                    validation_size=0,early_stopping_rounds=0,smoothing_rounds=0)
        model.fit(x,y,init_score=z)
        np.testing.assert_allclose(model.decision_function(x,init_score=z+1.)-
                                   model.decision_function(x,init_score=z),1.,atol=1e-6)

    def test_neural_interrupted_resume_matches_weights(self):
        cfg=dict(config(True),batch=24,nn_epochs=2)
        p=dict(width=16,blocks=2,dropout=.1,channels=4,lr=.001,weight_decay=.001)
        rng=np.random.default_rng(19);x=rng.normal(size=(96,6)).astype('float32');y=np.arange(96)%2
        chars=rng.integers(0,14,size=(96,6,20),dtype=np.uint8);z=np.zeros(96,np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            whole,_=train(x,y,chars,z,p,'cnn',cfg,Path(tmp)/'whole',17,2,policy='ema')
            calls=[0]
            def stop():
                calls[0]+=1
                if calls[0]>2:raise Paused('intentional interruption')
            with patch('s6e11_v6.neural.check_budget',side_effect=stop):
                with self.assertRaises(Paused):train(x,y,chars,z,p,'cnn',cfg,Path(tmp)/'resume',17,2,policy='ema')
            resumed,_=train(x,y,chars,z,p,'cnn',cfg,Path(tmp)/'resume',17,2,policy='ema')
            for name,w in whole.state_dict().items():self.assertTrue(torch.equal(w,resumed.state_dict()[name]),name)

    def test_optional_neural_refit_and_prediction_export(self):
        from s6e11_v6.core import atomic_npz,dump
        from s6e11_v6.neural import run
        cfg=config(True);cfg['include_neural']=True;rng=np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'design').mkdir()
            chars=rng.integers(0,14,size=(180,6,20),dtype=np.uint8);np.save(root/'chars.npy',chars)
            x=rng.normal(size=(180,6)).astype('float32');y=np.arange(180)%2;z=np.zeros(180,np.float32)
            for stage,train_ix,apps in [('fit',np.arange(100),{'select':np.arange(100,120),'audit':np.arange(120,140)}),
                                        ('full',np.arange(140),{'test':np.arange(140,180)})]:
                atomic_npz(root/'design'/f'{stage}_train.npz',x=x[train_ix],y=y[train_ix],offset=z[train_ix],ids=train_ix)
                for name,ix in apps.items():atomic_npz(root/'design'/f'{stage}_{name}.npz',x=x[ix],y=y[ix],offset=z[ix],ids=ix)
            for arch in ['tabm','cnn']:
                folder=root/arch;folder.mkdir()
                dump(folder/'chosen.json',dict(params=dict(width=16,blocks=2,dropout=.1,channels=4,lr=.001,weight_decay=.001),
                     epochs=2,policy='ema',status='ACTIVE'))
                run(root,arch,cfg)
                with np.load(folder/'full_predictions.npz') as p:
                    self.assertEqual(p['score'].shape,(40,));self.assertTrue(np.isfinite(p['score']).all())
                    np.testing.assert_array_equal(p['ids'],np.arange(140,180))
                self.assertTrue((folder/'model_b20.pt').exists())


if __name__=='__main__':unittest.main(verbosity=2)
