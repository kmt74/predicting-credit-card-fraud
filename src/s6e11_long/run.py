"""One command runs raw -> HPO -> nested pipeline -> freeze -> full refit -> exports."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from s6e11_v6.core import check_budget,Paused,dump,digest,atomic_npz,logodds,hash_object
from .data import prepare,resolve_baseline
from .config import config
from .features import FeatureBank
from .learners import Context,probe_hardware
from .training import screen_and_shortlist,confirm_pipeline,pipeline,read,scores,prune_design_arrays
from . import meta


def runtime(out,cfg):
    modules={}
    for name in ['s6e11_long','s6e11_v6']:
        for p in (Path(__file__).parents[1]/name).glob('*.py'):
            if name=='s6e11_v6' and p.name not in ['__init__.py','core.py','data.py','features.py','lineage.py','blend.py']:continue
            modules[name+'/'+p.name]=digest(p)
    packages=['numpy','pandas','scikit-learn','scipy','optuna','lightgbm','xgboost','catboost','joblib','threadpoolctl','interpret-core']
    record=dict(revision=cfg['revision'],python=list(sys.version_info[:2]),source=modules,
        versions={p:importlib.metadata.version(p) for p in packages})
    path=out/'runtime_contract.json'
    if path.exists():assert json.loads(path.read_text())==record,'Runtime/source changed; use same notebook/packages for resume'
    else:dump(path,record)


def export(out,roles,fit_result,final_result,cfg):
    folder=out/'wrapper';selected=joblib.load(folder/'selected.joblib');challenger=joblib.load(folder/'challenger.joblib')
    if (out/'anchors.npz').exists():anchor=read(out/'anchors.npz')['test']
    else:anchor=expit(final_result['base_full'][:,0])
    T=np.column_stack([logodds(anchor),final_result['fold'],final_result['full'],final_result['half']])
    frozen=json.loads((folder/'frozen.json').read_text());sample=pd.read_csv(out/'sample_submission.csv')
    assert np.array_equal(sample.id,roles['test_ids']) and np.array_equal(final_result['ids'],roles['test'])
    output={'submission.csv':meta.predict(selected,T),'submission_challenger.csv':meta.predict(challenger,T),
        'submission_anchor.csv':T[:,0],'submission_long_fold.csv':T[:,1],'submission_long_full.csv':T[:,2],'submission_long_half.csv':T[:,3]}
    for j,name in enumerate(final_result['names']):output['submission_'+str(name)+'.csv']=final_result['base_full'][:,j]
    manifest=[]
    for name,score in output.items():
        p=expit(score);mode='sigmoid'
        if name=='submission_anchor.csv' or (name=='submission.csv' and not frozen['accepted']):p=anchor.copy();mode='original_anchor'
        elif len(np.unique(p))<len(np.unique(score)):p=rankdata(score)/(len(score)+1);mode='rank_probability_to_preserve_float_order'
        assert np.isfinite(p).all() and len(p)==len(sample)
        d=sample.copy();d['is_fraud']=p;target=out/name;d.to_csv(target,index=False,float_format='%.17g')
        reread=pd.read_csv(target,float_precision='round_trip');assert np.array_equal(reread.id,sample.id) and reread.is_fraud.between(0,1).all()
        rank=rankdata(p);assert np.array_equal(rank,rankdata(reread.is_fraud)),'CSV changed ranking'
        manifest.append(dict(file=name,sha256=digest(target),rows=len(p),unique_scores=len(np.unique(score)),
            unique_probabilities=len(np.unique(reread.is_fraud)),probability_encoding=mode,rank_roundtrip_equal=True,
            rank_fingerprint=hashlib.sha256(rank.tobytes()).hexdigest()))
    atomic_npz(out/'final_bank.npz',ids=roles['test_ids'],score=T,names=np.array(['V4_anchor','long_fold','long_full','long_half']))
    dump(out/'submission_manifest.json',dict(files=manifest,accepted=frozen['accepted'],smoke=cfg['smoke'],public_auc=None,
        anchor='V4 a0.5 logistic rank' if (out/'anchors.npz').exists() else 'SMOKE-only M0 reference; not public V4'))


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-root',default='/kaggle/input');parser.add_argument('--competition-root',required=True)
    parser.add_argument('--baseline-root');parser.add_argument('--out',default='/kaggle/working/long_run')
    parser.add_argument('--resume-from');parser.add_argument('--session-hours',type=float,default=10.)
    parser.add_argument('--total-hours',type=float,default=26.);parser.add_argument('--hardware',choices=['AUTO','CPU','GPU'],default='AUTO')
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args(argv);cfg=config(args.smoke)
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if args.resume_from and not (out/'contract.json').exists():
        old=Path(args.resume_from).resolve();assert old!=out and (old/'contract.json').exists()
        assert json.loads((old/'contract.json').read_text())['config']['revision']==cfg['revision'],'Only LONG 1.0 output can resume this notebook'
        shutil.copytree(old,out,dirs_exist_ok=True)
    history=out/'sessions';history.mkdir(exist_ok=True)
    prior=sum(max(0,d['heartbeat']-d['start']) for d in [json.loads(p.read_text()) for p in history.glob('*.json')])
    start=time.time();duration=min(args.session_hours*3600,max(0,args.total_hours*3600-prior))
    os.environ['V6_DEADLINE']=str(start+max(0,duration-120))
    cfg['remaining_total_hours']=(args.total_hours*3600-prior)/3600
    # Runtime-only budget is excluded from input/source config identity.
    remaining=cfg.pop('remaining_total_hours');progress={'phase':'runtime/input'};stop=threading.Event();session=history/f'{time.time_ns()}.json'
    phase_spent=json.loads((out/'phase_time.json').read_text()) if (out/'phase_time.json').exists() else {}
    tick=dict(time=time.monotonic(),phase=progress['phase'])
    def phase_tick():
        now=time.monotonic();phase_spent[tick['phase']]=phase_spent.get(tick['phase'],0.)+now-tick['time']
        tick.update(time=now,phase=progress['phase']);dump(out/'phase_time.json',phase_spent)
    def heartbeat():
        k=0
        while not stop.is_set():
            phase_tick()
            dump(session,dict(start=start,heartbeat=time.time(),phase=progress['phase']))
            dump(out/'progress.json',dict(phase=progress['phase'],session_hours=(time.time()-start)/3600,cumulative_hours=(prior+time.time()-start)/3600))
            if k%6==0:print(f"LONG {(time.time()-start)/3600:.2f}h | {progress['phase']}",flush=True)
            k+=1;stop.wait(10.)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start();status,error='RUNNING',None;limiter=threadpool_limits(limits=cfg['threads'])
    dump(out/'status.json',dict(status=status,revision='long-1.0',smoke=cfg['smoke'],no_llm=True,neural=False))
    try:
        runtime(out,cfg);check_budget()
        if not cfg['smoke']:args.baseline_root=resolve_baseline(args.baseline_root or args.input_root)
        frame,roles,y=prepare(args.input_root,args.competition_root,out,cfg,args.baseline_root)
        roles=read(out/'roles.npz')
        if not cfg['smoke']:assert len(roles['full'])==699960 and len(roles['test'])==299984,'FULL requires complete S6E11 CSV, not a local sample'
        hardware=probe_hardware(out,'CPU' if cfg['smoke'] else args.hardware);print('BACKENDS',hardware,flush=True)
        path=out/'featurebank.joblib';progress['phase']='precision-aware feature banks'
        if not path.exists():
            temporary=path.with_suffix('.joblib.tmp');joblib.dump(FeatureBank(frame,cfg),temporary);os.replace(temporary,path)
        bank=joblib.load(path,mmap_mode='r')
        if not (out/'data_profile.json').exists():
            from .diagnostics import profile
            profile(frame,roles,y,bank,cfg,out)
        del frame
        dump(out/'feature_manifest.json',dict(raw_numeric_precision=bank.precision,numeric_digit_columns=list(bank.digits),
            hierarchy='exact -> cents/magnitude -> column cents -> compatible currency cents -> train prior',
            count_control='training only; explicit transductive option',sparse='training-only OHE rare pooling and numeric splines; cyclical sin/cos raw features',
            legacy_M0='original V6.2 fixed-C/encoding family retained as scratch reference',no_llm=True))
        if (out/'anchors.npz').exists():
            anchors=read(out/'anchors.npz')
            if not (out/'baseline_reproduction.json').exists():dump(out/'baseline_reproduction.json',dict(column='a0.5|logistic_rank',select=scores(y[roles['select']],logodds(anchors['select'])),
                audit='metrics deferred until wrapper freeze',public_from_user_image=.95146,new_public_score=None))
        ctx=Context(bank,y,out,cfg,hardware,len(roles['fit']));cfg['remaining_total_hours']=remaining-(time.time()-start)/3600
        cfg['total_deadline']=start+args.total_hours*3600-prior
        progress['phase']='screening and broad HPO';library=screen_and_shortlist(ctx,roles,progress)
        progress['phase']='whole pipeline nested confirmation';confirm_pipeline(ctx,roles,library,progress)
        progress['phase']='FIT crossfit stack and held-out predictions'
        held=np.r_[roles['select'],roles['audit']];fit=pipeline(ctx,roles['fit'],held,library,out/'fit_pipeline')
        n=len(roles['select']);bankS=np.column_stack([fit['fold'][:n],fit['full'][:n],fit['half'][:n]])
        bankA=np.column_stack([fit['fold'][n:],fit['full'][n:],fit['half'][n:]])
        if (out/'anchors.npz').exists():
            anchor=read(out/'anchors.npz');anchorS=logodds(anchor['select']);anchorA=logodds(anchor['audit'])
        else:anchorS=fit['base_full'][:n,0];anchorA=fit['base_full'][n:,0]
        S=np.column_stack([anchorS,bankS]);A=np.column_stack([anchorA,bankA])
        atomic_npz(out/'heldout_bank.npz',select=S,audit=A,select_ids=roles['train_ids'][roles['select']],audit_ids=roles['train_ids'][roles['audit']])
        progress['phase']='nested SELECT wrapper and freeze'
        meta.wrapper(S,A,y[roles['select']],y[roles['audit']],bank.groups[roles['select']],cfg,out)
        if (out/'baseline_reproduction.json').exists():
            report=json.loads((out/'baseline_reproduction.json').read_text());report['audit']=scores(y[roles['audit']],anchorA)
            dump(out/'baseline_reproduction.json',report)
        progress['phase']='full-data crossfit and full refits'
        recipe=json.loads((out/'fit_pipeline/meta_recipe.json').read_text())
        final=pipeline(ctx,roles['full'],roles['test'],library,out/'full_pipeline',locked_meta=recipe)
        manifests=[]
        for p in sorted((out/'full_pipeline/refit').glob('*/seed_*/manifest.json')):
            record=json.loads(p.read_text());assert record['signature']['train']==hash_object(roles['full'].tolist())
            manifests.append(dict(path=p.relative_to(out).as_posix(),sha256=digest(p),training_rows=len(roles['full']),spec=record['signature']['spec']))
        dump(out/'full_model_manifest.json',dict(models=manifests,meta_sha256=digest(out/'full_pipeline/meta.joblib'),
            featurebank_sha256=digest(out/'featurebank.joblib'),public_auc=None))
        progress['phase']='submissions and manifests';export(out,roles,fit,final,cfg)
        prune_design_arrays(ctx);status='COMPLETE'
    except Paused as e:status,error='PAUSED',str(e)
    except Exception:
        status,error='ERROR',traceback.format_exc();print(error,file=sys.stderr,flush=True)
    finally:
        stop.set();thread.join();phase_tick();limiter.restore_original_limits();dump(session,dict(start=start,heartbeat=time.time(),phase=progress['phase']))
        dump(out/'status.json',dict(status=status,error=error,revision='long-1.0',phase=progress['phase'],smoke=cfg['smoke'],no_llm=True,neural=False,
            elapsed_session_hours=(time.time()-start)/3600,cumulative_hours=(prior+time.time()-start)/3600,public_auc=None))
        (out/'RUN_SUMMARY.txt').write_text(f'LONG 1.0 {status}\nNo LLM/neural. Read research/library.json, confirmation/report.json, wrapper/frozen.json and audit_report.json.\n'
            'Main can equal V4; this does not establish improvement. COMPLETE+smoke=false required before submission.\n'
            'PAUSED: same notebook and original input plus the entire LONG output, not previous V6 output.\n'+(error or ''),encoding='utf-8')
    print('LONG STATUS',status,flush=True);return 0 if status=='COMPLETE' else 75 if status=='PAUSED' else 1


if __name__=='__main__':raise SystemExit(main())
