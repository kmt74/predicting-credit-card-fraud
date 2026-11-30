import argparse,importlib.metadata,json,os,shutil,sys,time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
from .core import defaults,recipes,check,Paused,load,dump,sha,npz,read,signature
from .trace import Trace,phase,event
from .data import read_data
from .features import KeyBank
from .learners import Context,hardware
from .training import train_bank
from .ensemble import select,inference,meta_fit,meta_predict,postprocess,zone_fit,zone_predict,unit,describe


def subset(bank,which):
    return dict(bank,fold=bank['fold'][which],full=bank['full'][which])


def metric(y,score):return dict(auc=float(roc_auc_score(y,score)),ap=float(average_precision_score(y,score)))


def export(path,sample,score,rank_output=False):
    p=unit(score) if rank_output else expit(score);encoding='percentile_rank' if rank_output else 'sigmoid'
    if len(np.unique(p))<len(np.unique(score)):p=unit(score);encoding='percentile_rank_to_preserve_order'
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    d=sample.copy();d['is_fraud']=p;d.to_csv(path,index=False,float_format='%.17g')
    actual=pd.read_csv(path,float_precision='round_trip')
    assert np.array_equal(actual.id,sample.id) and np.array_equal(rankdata(actual.is_fraud),rankdata(p))
    return dict(file=Path(path).name,sha256=sha(path),rows=len(d),encoding=encoding,rank_roundtrip=True)


def pipeline(cfg):
    out=Path(cfg['out'])
    with phase('read original data and fresh split'):
        frame,y,groups,roles,sample,data_contract=read_data(cfg)
        versions={}
        for name in ['numpy','pandas','scipy','scikit-learn','joblib','lightgbm','catboost','xgboost']+(['torch','tabm','rtdl-num-embeddings'] if cfg['include_neural'] else []):versions[name]=importlib.metadata.version(name)
        config={k:v for k,v in cfg.items() if k not in ['out','input_root','competition_root','resume_from','session_hours','total_hours']}
        contract=dict(config=config,data=data_contract,source={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},versions=versions,python=list(sys.version_info[:2]))
        path=out/'run_contract.json'
        if path.exists() and load(path)!=contract:
            raise AssertionError('V11 data/config/source/packages changed: use exact V11 release for resume; V10 caches are not V11 training evidence')
        else:dump(path,contract)
        check(cfg)
    with phase('precision and generator-aware feature bank'):
        bank=KeyBank(frame,cfg);dump(out/'feature_manifest.json',dict(keys=bank.names,key_count=len(bank.names),raw_features=bank.raw.shape[1],
            semantics='Raw lexical digits/prefixes + fixed joint keys + pooled fractions. No GPT tokenizer/LLM.',
            encoders='Target rates/counts fit training partition only; training features inner-crossfit; factorization vocab is target-free over train+test',
            unseen='Training prior for unseen target rates, zero training count',dense_cache='RAM only, bounded to one cached design'))
        hw=hardware(cfg);dump(out/'hardware.json',hw);event('HARDWARE_PROBED',**hw)
        ctx=Context(bank,y,groups,cfg,hw);specs=recipes(cfg)
        dump(out/'model_plan.json',dict(specs=specs,seeds=cfg['model_seeds'],models=len(specs)*len(cfg['model_seeds']),
            stages=['DEV HPO/crossfit/refit','ensemble selection/freeze/AUDIT','full-data HPO/crossfit/refit/export'],V4_imported=False))
    held=np.r_[roles['select'],roles['audit']]
    with phase('fresh DEV model bank: HPO, crossfit and refits'):
        dev,choices=train_bank(ctx,roles['dev'],held,specs,out/'development')
    with phase('new-bank ensemble selection and freeze'):
        frozen,meta=select(dev,y,groups,frame,roles,cfg,out/'ensemble')
        nS=len(roles['select'])
        assert np.array_equal(dev['apply_ids'],held)
    with phase('report frozen model on AUDIT before final training'):
        audit_path=out/'audit_report.json'
        if not audit_path.exists():
            scores,base,zone=inference(subset(dev,slice(nS,None)),frozen,meta,frame,roles['audit'])
            report=dict(rows=len(roles['audit']),positives=int(y[roles['audit']].sum()),
                selected=metric(y[roles['audit']],scores),before_postprocess=metric(y[roles['audit']],base),
                selected_from='DEV meta-CV + SELECT; AUDIT labels not used to choose model, policy, weights, or zones',
                zone_rows=int(zone.sum()),zone_frauds=int(y[roles['audit']][zone].sum()),
                interpretation='This run has held-out AUDIT; entire competition data have prior development history, so it is not claimed globally untouched.',
                no_V4_anchor=True,public_auc=None)
            report['members']={str(n):metric(y[roles['audit']],dev['full'][nS:,j]) for j,n in enumerate(dev['names'])}
            dump(audit_path,report);event('FROZEN_AUDIT',**report)
    with phase('full-data retuning, crossfit and full refits'):
        check(cfg)
        final,final_choices=train_bank(ctx,roles['full'],roles['test'],specs,out/'final',locked=None if cfg['full_retune'] else choices)
        assert final['names'].tolist()==frozen['base_names']
    with phase('refit frozen meta recipe on full OOF and replay rank fusion'):
        model=meta_fit(final['oof'],y[roles['full']],final['families'],frozen['recipe'],cfg)
        joblib.dump(model,out/'final_meta.joblib',compress=3)
        dump(out/'final_meta_weights.json',describe(model,final['names']))
        P=final['fold'] if frozen['inference']=='fold' else final['full'] if frozen['inference']=='full' else .5*(final['fold']+final['full'])
        before=meta_predict(model,P)
        oof_score=meta_predict(model,final['oof']);_,cap=postprocess(oof_score,final['oof'][:,frozen['additive_index']],np.zeros(len(oof_score),bool),frozen['post'])
        final_rules=zone_fit(frame.iloc[roles['full']],y[roles['full']]);zone=zone_predict(frame.iloc[roles['test']],final_rules)
        score,_=postprocess(before,P[:,frozen['additive_index']],zone,frozen['post'],cap)
        dump(out/'final_replay.json',dict(frozen_recipe=frozen,full_fit_cap=cap,full_fit_zones=final_rules,
            note='Recipe family/inference/alpha/zone policy frozen before AUDIT. Meta weights, clipping scale and zone thresholds refit on complete final training data.',
            all_training_rows=len(roles['full']),new_public_score=None))
        npz(out/'prediction_bank.npz',train_ids=read(out/'roles.npz')['train_ids'],test_ids=sample.id.to_numpy(),oof=final['oof'],
            test_fold=final['fold'],test_full=final['full'],names=final['names'],families=final['families'])
    with phase('CSV export and model/refit manifests'):
        manifests=[export(out/'submission.csv',sample,score,True),export(out/'submission_before_rank_fusion.csv',sample,before,True),
            export(out/'submission_additive_control.csv',sample,P[:,frozen['additive_index']])]
        for j,name in enumerate(final['names']):manifests.append(export(out/('submission_'+str(name)+'.csv'),sample,final['full'][:,j]))
        fold_meta=meta_predict(model,final['fold']);full_meta=meta_predict(model,final['full'])
        manifests.extend([export(out/'submission_fold_ensemble.csv',sample,fold_meta,True),export(out/'submission_full_refit_ensemble.csv',sample,full_meta,True)])
        model_manifests=[load(p) for p in (out/'final/refit').glob('*/done.json')]
        assert len(model_manifests)==len(final['names']) and all(r['training_rows']==len(roles['full']) for r in model_manifests)
        dump(out/'submission_manifest.json',dict(files=manifests,smoke=cfg['smoke'],public_auc=None,V4_predictions=False,public_predictions=False,runtime_LLM=False))
        dump(out/'full_refit_manifest.json',dict(models=model_manifests,meta_sha256=sha(out/'final_meta.joblib'),
            training_rows=len(roles['full']),final_choices=final_choices,all_members_complete=True))
        (out/'RUN_SUMMARY.txt').write_text('V11 fresh train COMPLETE\nOnly COMPLETE with smoke=false is a full competition run. No V4/public predictions/LLM.\nRead audit_report.json, ensemble/selection_frozen.json and full_refit_manifest.json.\nNo claimed public improvement until scored by Kaggle. Send debug_bundle.zip for diagnosis.\n',encoding='utf-8')
    return frozen


def run(cfg):
    out=Path(cfg['out']);out.mkdir(parents=True,exist_ok=True)
    if cfg.get('resume_from') and not (out/'run_contract.json').exists():
        old=Path(cfg['resume_from']).resolve();assert old!=out.resolve() and (old/'run_contract.json').exists();shutil.copytree(old,out,dirs_exist_ok=True)
    prior=sum(float(load(p).get('elapsed',0)) for p in (out/'sessions').glob('*.json')) if (out/'sessions').exists() else 0.
    remaining=min(cfg['session_hours']*3600,max(0,cfg['total_hours']*3600-prior))
    previous=os.environ.get('V11_DEADLINE');os.environ['V11_DEADLINE']=str(time.time()+max(0,remaining-120))
    try:
        with Trace(out,cfg):return pipeline(cfg)
    finally:
        if previous is None:os.environ.pop('V11_DEADLINE',None)
        else:os.environ['V11_DEADLINE']=previous


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args();cfg=load(args.config)
    try:run(cfg);return 0
    except Paused:return 75


if __name__=='__main__':raise SystemExit(main())
