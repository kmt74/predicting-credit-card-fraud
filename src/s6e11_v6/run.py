"""Revision 6.2: screen -> nested confirmation -> refit -> nested meta -> audit."""
import argparse
import importlib.metadata
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

from .core import Paused,check_budget,config,digest,dump


def runtime(out,cfg):
    packages=['numpy','pandas','scikit-learn','scipy','optuna','lightgbm','xgboost','catboost','joblib','threadpoolctl']
    d=dict(code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')
                 if p.name not in ['models.py','neural.py','ebm.py']},
           versions={n:importlib.metadata.version(n) for n in packages},revision=cfg['revision'])
    path=out/'runtime_contract.json'
    if path.exists():assert json.loads(path.read_text())==d,'Source/library changed. Resume with the same revision notebook and inputs.'
    else:dump(path,d)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--input-root',default='/kaggle/input');p.add_argument('--competition-root',required=True)
    p.add_argument('--baseline-root');p.add_argument('--out',default='/kaggle/working/v6r2_run')
    p.add_argument('--resume-from');p.add_argument('--session-hours',type=float,default=10.5)
    p.add_argument('--total-hours',type=float,default=26.);p.add_argument('--smoke',action='store_true')
    p.add_argument('--prepare-only',action='store_true');args=p.parse_args(argv);cfg=config(args.smoke)
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if args.resume_from and not (out/'contract.json').exists():
        old=Path(args.resume_from).resolve();assert old!=out and (old/'contract.json').exists()
        assert json.loads((old/'contract.json').read_text())['config'].get('revision')==cfg['revision'],'Resume requires V6 revision 6.2 output'
        shutil.copytree(old,out,dirs_exist_ok=True)
    history=out/'sessions';history.mkdir(exist_ok=True)
    prior=sum(max(0,d['heartbeat']-d['start']) for d in [json.loads(f.read_text()) for f in history.glob('*.json')])
    start=time.time();duration=min(args.session_hours*3600,args.total_hours*3600-prior)
    os.environ['V6_DEADLINE']=str(start+max(0,duration-180))
    session=history/f'{time.time_ns()}.json';finished=threading.Event();progress={'phase':'input'}
    dump(out/'status.json',dict(status='RUNNING',revision='6.2',smoke=cfg['smoke'],no_llm=True,neural=False))
    def heartbeat():
        ticks=0
        while not finished.is_set():
            dump(session,dict(start=start,heartbeat=time.time(),phase=progress['phase']))
            dump(out/'progress.json',dict(phase=progress['phase'],elapsed_session_hours=(time.time()-start)/3600))
            if ticks%6==0:print(f"V6.2 elapsed {(time.time()-start)/3600:.2f}h | {progress['phase']}",flush=True)
            ticks+=1;finished.wait(10.)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    status,error='RUNNING',None
    try:
        runtime(out,cfg);check_budget()
        from .data import prepare
        from .prepare import designs
        frame,roles,y=prepare(args.input_root,args.competition_root,out,cfg,args.baseline_root)
        progress['phase']='inner encoding and genuinely crossfit GLM margin'
        designs(frame,roles,y,out,cfg,stages=('inner',))
        if not (out/'data_profile.json').exists():
            import joblib
            from .diagnostics import run as diagnostics
            bank=joblib.load(out/'keybank.joblib',mmap_mode='r');diagnostics(frame,roles,y,out,cfg,bank);del bank
        if args.prepare_only:status='PREPARED'
        else:
            from .experiments import tune,refit
            from .confirmation import run as confirmation
            progress['phase']='controlled screening and shortlist HPO'
            candidates=tune(out,cfg)
            progress['phase']='nested base confirmation; historical anchor excluded'
            report=confirmation(out,candidates,cfg)
            eligible={r['name'] for r in report['candidates'] if r['eligible']}
            candidates=[r for r in candidates if r['spec']['name'] in eligible]
            dump(out/'final_candidates.json',dict(candidates=candidates,excluded='Failed conditional nested confirmation vs refitted GLM'))
            need_margin=any((not r['spec']['native'] and r['spec']['residual']) or r['spec']['hard'] for r in candidates)
            progress['phase']='FIT/full transforms and full refits of eligible candidates'
            designs(frame,roles,y,out,cfg,stages=('fit','full'),need_margin=need_margin)
            del frame,roles,y
            refit(out,candidates,cfg)
            check_budget();progress['phase']='nested meta selection and crossfit calibration'
            from .blend import run as blend
            report=blend(out,args.baseline_root,cfg);print(json.dumps(report,indent=2),flush=True)
            status='COMPLETE'
    except Paused as exc:status,error='PAUSED',str(exc)
    except Exception:
        status,error='ERROR',traceback.format_exc();print(error,file=sys.stderr,flush=True)
    finally:
        finished.set();thread.join();dump(session,dict(start=start,heartbeat=time.time(),phase=progress['phase']))
        dump(out/'status.json',dict(status=status,error=error,revision='6.2',no_llm=True,neural=False,smoke=cfg['smoke'],
             phase=progress['phase'],elapsed_session_hours=(time.time()-start)/3600,
             cumulative_hours=(prior+time.time()-start)/3600,public_auc=None))
        (out/'RUN_SUMMARY.txt').write_text(f'V6 revision 6.2 {status}\nNo neural or LLM. Read research/, confirmation/, frozen_selection.json and audit_report.json.\n'
             'COMPLETE + smoke=false required. PAUSED: same revision notebook + entire output + same original inputs.\n'
             'A rejected challenger leaves main equal to V4; this is not a new score improvement.\n'+(error or ''),encoding='utf-8')
    print('V6.2 STATUS',status,flush=True)
    return 0 if status in ['COMPLETE','PREPARED'] else 75 if status=='PAUSED' else 1


if __name__=='__main__':raise SystemExit(main())
