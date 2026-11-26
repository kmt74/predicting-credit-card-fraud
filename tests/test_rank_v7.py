import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from s6e11_rank_v7.recipes import percentile,rank_logit,monya_v8,monya_v6,dennis_v52,clipped_continuation,zone_bottom
from s6e11_rank_v7.inputs import aligned,acquire,sha,ARTIFACTS,competition
from s6e11_rank_v7.zones import masks,binary_flag,audit,FLAGS
from s6e11_rank_v7.run import export
from s6e11_rank_v7.own_tuning import tune,fit_cap,apply,grid


def fixture(n=600):
    rng=np.random.default_rng(40)
    f=pd.DataFrame(dict(id=np.arange(n),merchant_risk_score=rng.uniform(0,100,n),velocity_score=rng.uniform(0,100,n),
        cvv_retry_count=np.zeros(n),prior_disputes=np.zeros(n)))
    for flag in FLAGS:f[flag]=False
    f['is_fraud']=(np.arange(n)%10==0).astype(int)
    return f


class Tests(unittest.TestCase):
    def test_average_ties_and_bad_inputs(self):
        np.testing.assert_array_equal(percentile([2,1,1]),(rankdata([2,1,1])-.5)/3)
        for values in [[],[1,np.nan],[1,np.inf],[[1,2]]]:
            with self.assertRaises(ValueError):percentile(values)

    def test_zone_boundary_and_string_boolean_parity(self):
        f=fixture(8);f['merchant_risk_score']=[13.09,13.1,20.,33.8,25.,33.81,25.01,50.]
        f['velocity_score']=[100.,100.,4.1,4.1,6.,4.1,6.,1.]
        m=masks(f);np.testing.assert_array_equal(m['union'],[True,False,True,True,True,False,False,False])
        strings=f.copy()
        for name in FLAGS:strings[name]=strings[name].map({False:'False',True:'True'})
        for name,z in m.items():np.testing.assert_array_equal(z,masks(strings)[name])
        strings.loc[0,FLAGS[0]]='unknown'
        with self.assertRaises(ValueError):masks(strings)

    def test_monya8_formula_numerical_parity(self):
        rng=np.random.default_rng(4);ag,a4,mz=[rng.random(1000) for _ in range(3)];z=np.arange(1000)%11==0
        U=lambda x:(rankdata(x)-.5)/len(x);L=lambda x:logit(np.clip(U(x),1e-6,1-1e-6))
        expected=U(.70*U(expit(L(ag)+.70*(L(ag)-L(a4))))+.30*U(mz)-2*z)
        np.testing.assert_array_equal(monya_v8(ag,a4,mz,z),expected)

    def test_monya6_historical_formula_is_not_v8(self):
        rng=np.random.default_rng(8);ag,a4,dennis=[rng.random(500) for _ in range(3)];z=np.arange(500)%13==0
        a,b,c=map(percentile,[ag,a4,dennis]);core=np.clip(a+.65*(a-b),0,1);top=.5*c+.5*core
        expected=percentile(np.clip(top+.06*(top-b),0,1)-2*z)
        np.testing.assert_array_equal(monya_v6(ag,a4,dennis,z),expected)
        self.assertFalse(np.array_equal(expected,monya_v8(ag,a4,dennis,z)))

    def test_dennis52_formula_with_ties_and_tails(self):
        rng=np.random.default_rng(6);a=np.round(rng.random(1000),2);b=rng.random(1000)
        left,right=rank_logit(a),rank_logit(b);gap=right-left;cap=np.quantile(abs(gap),.95)
        score=left+(.1/(1+abs(left)/3))*np.clip(gap,-cap,cap)
        result,actual=dennis_v52(a,b);np.testing.assert_array_equal(result,(rankdata(score)-.5)/len(score));self.assertEqual(actual,cap)

    def test_mz_cap_uses_outside_zones(self):
        rng=np.random.default_rng(9);a,b=rng.random(200),rng.random(200);z=np.arange(200)%3==0
        score,cap=clipped_continuation(a,b,z);gap=rank_logit(a)-rank_logit(b)
        self.assertEqual(cap,np.quantile(abs(gap[~z]),.99));self.assertLess(score[z].max(),score[~z].min())
        with self.assertRaises(ValueError):clipped_continuation(a,b,np.ones(200,bool))

    def test_safe_id_alignment_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'submission.csv';pd.DataFrame(dict(id=[2,1,3],is_fraud=[.2,.1,.3])).to_csv(p,index=False)
            np.testing.assert_array_equal(aligned(p,np.array([1,2,3])),[.1,.2,.3])
            with self.assertRaises(ValueError):aligned(p,np.array([1,2,4]))
            pd.DataFrame(dict(id=[1,1,3],is_fraud=[.2,.1,.3])).to_csv(p,index=False)
            with self.assertRaises(ValueError):aligned(p,np.array([1,2,3]))

    def test_hash_match_not_filename_or_newer_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'submission.csv';source.write_text('id,is_fraud\n1,0.1\n')
            altered=root/'other';altered.mkdir();(altered/'submission.csv').write_text('id,is_fraud\n1,0.9\n')
            spec={'ag':dict(ARTIFACTS['ag'],sha256=sha(source))}
            with patch.dict('s6e11_rank_v7.inputs.ARTIFACTS',spec,clear=True):
                self.assertEqual(acquire(root,root,['ag'],False)['ag'],source)
                source.unlink()
                with self.assertRaises(FileNotFoundError):acquire(root,root,['ag'],False)

    def test_export_rank_and_exact_fraction_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'submission.csv';score=percentile(np.array([0,0,5,1,1,10.]));record=export(p,np.arange(6),score)
            self.assertTrue(record['rank_roundtrip_equal']);self.assertEqual(record['sha256'],sha(p))

    def test_zone_binomial_bound_and_union_count(self):
        train=fixture(100);test=fixture(40);train['is_fraud']=(train.merchant_risk_score>90).astype(int)
        report,a,b=audit(train,test);self.assertEqual(report['union']['train_rows'],int(a['union'].sum()))
        self.assertGreater(report['union']['one_sided_95_upper'],0)

    def test_own_tuner_audit_labels_do_not_change_frozen_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);comp=root/'comp';comp.mkdir();f=fixture(500);te=fixture(60);te.id+=1000
            f.to_csv(comp/'train.csv',index=False);te.drop(columns='is_fraud').to_csv(comp/'test.csv',index=False)
            te[['id','is_fraud']].to_csv(comp/'sample_submission.csv',index=False)
            rng=np.random.default_rng(7);base=rng.normal(size=500);alt=base+.2*f.is_fraud
            for name,ix in [('select',np.arange(300)),('audit',np.arange(300,500))]:
                pd.DataFrame(dict(id=f.id[ix],is_fraud=f.is_fraud[ix],tree=base[ix],tabular=alt[ix])).to_csv(root/(name+'.csv'),index=False)
            pd.DataFrame(dict(id=te.id,tree=rng.normal(size=60),tabular=rng.normal(size=60))).to_csv(root/'test.csv',index=False)
            cfg=dict(out=str(root/'run_a'),select_file=str(root/'select.csv'),audit_file=str(root/'audit.csv'),test_file=str(root/'test.csv'),
                base_column='tree',alternative_column='tabular',deep=False,outer_folds=2)
            first=tune(cfg,comp)
            # Change only held-out labels and matching raw train labels; SELECT remains identical.
            d=pd.read_csv(root/'audit.csv');d.is_fraud=1-d.is_fraud;d.to_csv(root/'audit.csv',index=False)
            f.loc[300:,'is_fraud']=1-f.loc[300:,'is_fraud'];f.to_csv(comp/'train.csv',index=False);cfg['out']=str(root/'run_b')
            second=tune(cfg,comp)
            for name in ['selected','candidate','accepted','mean_delta','nested_folds']:self.assertEqual(first[name],second[name])


if __name__=='__main__':unittest.main(verbosity=2)
