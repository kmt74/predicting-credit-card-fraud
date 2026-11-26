import json,sys,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from s6e11_rank_v7.debug import logged,phase,clean
from s6e11_rank_v7.zones import FLAGS
from s6e11_own_rank.data import build_bank,load,sha
from s6e11_own_rank.zones import learn,apply_rules
from s6e11_own_rank.optimizer import auc,fit,predict,views,nested,sample
from s6e11_own_rank.run import defaults,run


def fixture(root):
    rng=np.random.default_rng(4);n=1000;nt=120;comp=root/'competition';base=root/'V4';comp.mkdir();base.mkdir()
    f=pd.DataFrame({'id':np.arange(n+nt),'merchant_risk_score':rng.uniform(0,100,n+nt),
        'velocity_score':rng.uniform(0,100,n+nt),'cvv_retry_count':np.zeros(n+nt),'prior_disputes':np.zeros(n+nt)})
    for c in FLAGS:f[c]=False
    for j in range(14):f[f'other{j}']=rng.normal(size=n+nt)
    y=(np.arange(n)%10==0).astype(int);tr=f.iloc[:n].copy();tr['is_fraud']=y;te=f.iloc[n:].copy()
    assert len(tr.columns)==26
    tr.to_csv(comp/'train.csv',index=False);te.to_csv(comp/'test.csv',index=False)
    sample=pd.DataFrame(dict(id=te.id.to_numpy()[::-1],is_fraud=0.));sample.to_csv(comp/'sample_submission.csv',index=False)
    p=rng.uniform(.001,.2,(n+nt,3));p[:n,1]=np.clip(.1*y+.1*p[:n,1],.001,.9)
    for role,ix in [('fit',np.arange(600)),('select',np.arange(600,800)),('audit',np.arange(800,1000))]:
        d=pd.DataFrame(dict(id=tr.id.iloc[ix],is_fraud=y[ix]))
        if role!='fit':
            d['a0.5|logistic_rank']=p[ix,0];d['a0.5|single::v4_lightgbm']=p[ix,1];d['a0.5|single::v4_glm']=p[ix,2]
        d.to_csv(base/('oof_fit_v4.csv' if role=='fit' else role+'_predictions.csv'),index=False)
    for name,j in [('logistic_rank',0),('v4_lightgbm',1),('v4_glm',2)]:
        pd.DataFrame(dict(id=te.id,is_fraud=p[n:,j])).to_csv(base/('submission_'+name+'.csv'),index=False)
    cfg=defaults();cfg.update(input_root=str(root),competition_root=str(comp),v4_root=str(base),out=str(root/'out'),full=False,
        search_rows=1000,outer_folds=2,shortlist=2,correction_stages=1,alphas=[0.,.1,.35],quantiles=[.95],tails=[3.],
        zone_min_rows=20,zone_min_novel=10,zone_max_upper=.2)
    return cfg,tr,te,p


class Tests(unittest.TestCase):
    def test_error_logs_original_phase_and_small_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'original cause'):
                with logged(tmp,'test',dict(mode='test')):
                    with phase('bad input'):raise ValueError('original cause')
            status=load(Path(tmp)/'status.json');self.assertEqual(status['status'],'ERROR');self.assertEqual(status['phase'],'bad input')
            self.assertIn('original cause',(Path(tmp)/'last_error.txt').read_text())
            events=[json.loads(s) for s in (Path(tmp)/'logs/events.jsonl').read_text().splitlines()]
            self.assertTrue(any(r['event']=='RUN_ERROR' for r in events))
            with zipfile.ZipFile(Path(tmp)/'debug_bundle.zip') as z:self.assertIn('last_error.txt',z.namelist());self.assertIsNone(z.testzip())

    def test_redact_query_and_bearer(self):
        s=clean('https://example.org/x?token=secret Bearer abc.def')
        self.assertNotIn('secret',s);self.assertNotIn('abc.def',s)

    def test_bank_uses_own_roles_and_reorders_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,tr,te,p=fixture(Path(tmp));Path(cfg['out']).mkdir();b=build_bank(cfg)
            np.testing.assert_allclose(b['T'][:,0],p[1000:,0][::-1]);self.assertEqual(b['S'].shape,(200,3))
            self.assertFalse(load(Path(cfg['out'])/'input_manifest.json')['public_prediction_files_loaded'])

    def test_optional_smoke_tabular_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,tr,te,p=fixture(Path(tmp));Path(cfg['out']).mkdir();folder=Path(tmp)/'tabular';folder.mkdir()
            (folder/'select_predictions_tabular.csv').write_text('id,is_fraud,tabm\n')
            (folder/'status.json').write_text(json.dumps(dict(status='COMPLETE',smoke=True)))
            b=build_bank(cfg);self.assertEqual(len(b['names']),3)
            self.assertIn('Only COMPLETE FULL',load(Path(cfg['out'])/'input_manifest.json')['skipped'][0]['reason'])

    def test_valid_tabular_added_only_matching_ids_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,tr,te,p=fixture(Path(tmp));Path(cfg['out']).mkdir();folder=Path(tmp)/'tabular';folder.mkdir()
            for role,ix in [('select',np.arange(600,800)),('audit',np.arange(800,1000))]:
                pd.DataFrame(dict(id=tr.id[ix],is_fraud=tr.is_fraud[ix],tabm=p[ix,1]*.9)).to_csv(folder/(role+'_predictions_tabular.csv'),index=False)
            pd.DataFrame(dict(id=te.id,tabm=p[1000:,1]*.9)).to_csv(folder/'test_predictions_tabular.csv',index=False)
            (folder/'status.json').write_text(json.dumps(dict(status='COMPLETE',smoke=False)))
            b=build_bank(cfg);self.assertEqual(len(b['names']),4)
            self.assertTrue(any('tabm' in n for n in b['names']))

    def test_learned_zone_has_zero_fit_frauds_and_no_heldout_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,tr,te,p=fixture(Path(tmp));fit=tr.iloc[:600];doc=learn(fit,fit.is_fraud.to_numpy(),cfg)
            z=apply_rules(fit,doc['rules']);self.assertEqual(int(fit.is_fraud.to_numpy()[z].sum()),0)
            changed=tr.copy();changed.loc[600:,'is_fraud']=1-changed.loc[600:,'is_fraud']
            self.assertEqual(doc,learn(changed.iloc[:600],changed.is_fraud.iloc[:600].to_numpy(),cfg))

    def test_long_bank_checks_role_labels_before_adding_logits(self):
        from scipy.special import logit
        with tempfile.TemporaryDirectory() as tmp:
            cfg,tr,te,p=fixture(Path(tmp));Path(cfg['out']).mkdir();folder=Path(tmp)/'long';folder.mkdir()
            (folder/'status.json').write_text(json.dumps(dict(status='COMPLETE',smoke=False)))
            si=np.arange(600,800);ai=np.arange(800,1000)
            np.savez(folder/'roles.npz',train_ids=tr.id,select=si,audit=ai,y=tr.is_fraud)
            np.savez(folder/'heldout_bank.npz',select_ids=tr.id[si],audit_ids=tr.id[ai],
                select=logit(p[si,:2]*.8),audit=logit(p[ai,:2]*.8))
            np.savez(folder/'final_bank.npz',ids=te.id,score=logit(p[1000:,:2]*.8),names=np.array(['anchor','long_full']))
            b=build_bank(cfg);self.assertEqual(len(b['names']),5)
            wrong=tr.is_fraud.to_numpy().copy();wrong[si]=1-wrong[si]
            np.savez(folder/'roles.npz',train_ids=tr.id,select=si,audit=ai,y=wrong)
            b=build_bank(cfg);self.assertEqual(len(b['names']),3)
            self.assertTrue(any('LONG labels differ' in r['reason'] for r in load(Path(cfg['out'])/'input_manifest.json')['skipped']))

    def test_fast_auc_matches_sklearn_with_ties(self):
        y=np.arange(100)%4==0;p=np.arange(100)%7
        self.assertAlmostEqual(auc(y.astype(int),p),roc_auc_score(y,p),places=14)

    def test_search_retains_every_rare_positive(self):
        y=(np.arange(5000)%100==0).astype(int);ix=sample(y,400,17)
        self.assertEqual(len(ix),400);self.assertTrue(set(np.flatnonzero(y))<=set(ix))
        self.assertEqual(len(ix),len(np.unique(ix)))

    def test_correction_apply_never_reads_heldout_targets(self):
        rng=np.random.default_rng(8);P=rng.uniform(.001,.9,(120,3));y=(np.arange(120)%5==0).astype(int)
        cfg=defaults();cfg.update(search_rows=100,shortlist=1,correction_stages=1,alphas=[0.,.1],quantiles=[.95],tails=[3.])
        recipe=fit(P[:80],y[:80],['anchor','tree','mlp'],['anchor','trees','neural_tabular'],np.zeros(80,bool),cfg,7)
        self.assertGreaterEqual(recipe['conditional_auc'],auc(y[:80],P[:80,0])-1e-12)
        result=predict(P[80:],['anchor','tree','mlp'],['anchor','trees','neural_tabular'],np.zeros(40,bool),recipe)
        y[80:]=1-y[80:]
        np.testing.assert_array_equal(result,predict(P[80:],['anchor','tree','mlp'],['anchor','trees','neural_tabular'],np.zeros(40,bool),recipe))

    def test_pipeline_resume_csv_equality_and_failure_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,tr,te,p=fixture(Path(tmp));first=run(cfg);out=Path(cfg['out']);before=sha(out/'submission.csv')
            report=load(out/'nested_select_report.json');self.assertEqual(len(report['folds']),2)
            self.assertTrue((out/'debug_bundle.zip').exists());self.assertEqual(load(out/'status.json')['status'],'COMPLETE')
            second=run(cfg);self.assertEqual(before,sha(out/'submission.csv'));self.assertEqual(first,second)
            (out/'selection_frozen.json').unlink()
            with patch('s6e11_own_rank.optimizer.fit',side_effect=RuntimeError('must reuse fold')):
                # All outer folds are already complete; only final selection should reach patched fit.
                b=build_bank(cfg);evidence,_,_=nested(b['S'],b['yS'],b['names'],b['families'],np.zeros(200,bool),
                    np.arange(200),cfg)
            self.assertEqual(len(evidence['folds']),2)

    def test_audit_perturbation_cannot_change_frozen_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,tr,te,p=fixture(Path(tmp));first=run(cfg)
            d=pd.read_csv(Path(cfg['v4_root'])/'audit_predictions.csv');d.is_fraud=1-d.is_fraud
            d.to_csv(Path(cfg['v4_root'])/'audit_predictions.csv',index=False)
            tr.loc[800:,'is_fraud']=1-tr.loc[800:,'is_fraud'];tr.to_csv(Path(cfg['competition_root'])/'train.csv',index=False)
            cfg['out']=str(Path(tmp)/'other');second=run(cfg)
            for name in ['accepted','recipe','challenger','nested_mean_delta']:self.assertEqual(first[name],second[name])


if __name__=='__main__':unittest.main(verbosity=2)
