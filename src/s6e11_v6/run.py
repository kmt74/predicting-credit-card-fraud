import argparse
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from .core import Paused,check_budget,config,digest,dump


def runtime(out,cfg):
    packages=['numpy','pandas','scikit-learn','scipy','optuna','lightgbm','xgboost','catboost','interpret-core']
    if cfg['include_neural']:packages+=['torch','tabm']
    d=dict(code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
           versions={n:importlib.metadata.version(n) for n in packages})
    path=out/'runtime_contract.json'
    if path.exists():assert json.loads(path.read_text())==d,'Changed source/library version; use a new run'
    else:dump(path,d)


def worker(out,arch,cfg):
    try:
        from .neural import run
        run(out,arch,cfg);return 0
    except Paused as exc:
        dump(Path(out)/arch/'status.json',dict(status='PAUSED',reason=str(exc)));return 75
    except Exception:
        dump(Path(out)/arch/'status.json',dict(status='ERROR',traceback=traceback.format_exc()));raise


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--input-root',default='/kaggle/input');p.add_argument('--competition-root',required=False)
    p.add_argument('--baseline-root');p.add_argument('--out',default='/kaggle/working/v6_run')
    p.add_argument('--resume-from');p.add_argument('--session-hours',type=float,default=10.5)
    p.add_argument('--total-hours',type=float,default=26.);p.add_argument('--smoke',action='store_true')
    p.add_argument('--cpu-ok',action='store_true');p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--neural',action='store_true',help='Optional TabM/CNN experiments; off by default')
    p.add_argument('--worker',choices=['tabm','cnn']);args=p.parse_args(argv);cfg=config(args.smoke)
    cfg['include_neural']=args.neural or bool(args.worker)
    if args.worker:return worker(args.out,args.worker,cfg)
    assert args.competition_root,'Set --competition-root'
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if args.resume_from and not (out/'contract.json').exists():
        old=Path(args.resume_from).resolve();assert old!=out and (old/'contract.json').exists()
        shutil.copytree(old,out,dirs_exist_ok=True)
    history=out/'sessions';history.mkdir(exist_ok=True)
    prior=sum(max(0,d['heartbeat']-d['start']) for d in [json.loads(f.read_text()) for f in history.glob('*.json')])
    start=time.time();duration=min(args.session_hours*3600,args.total_hours*3600-prior)
    os.environ['V6_DEADLINE']=str(start+max(0,duration-180))
    session=history/f'{time.time_ns()}.json';finished=threading.Event();processes=[];handles=[]
    def heartbeat():
        ticks=0
        while not finished.is_set():
            dump(session,dict(start=start,heartbeat=time.time()))
            if ticks%6==0:
                counts={n:len(list((out/n).glob('trial_*/metrics.json'))) for n in ['tabm','cnn']}
                print(f'Elapsed {(time.time()-start)/3600:.2f}h | NN completed trials {counts}',flush=True)
            ticks+=1;finished.wait(10.)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    status,error='RUNNING',None
    try:
        if cfg['include_neural']:
            import torch
            if not cfg['smoke'] and not args.cpu_ok and not args.prepare_only:
                assert torch.cuda.device_count()>=2,'Select GPU T4 x2'
        runtime(out,cfg);check_budget()
        from .data import prepare
        from .prepare import designs
        frame,roles,y=prepare(args.input_root,args.competition_root,out,cfg,args.baseline_root)
        if not (out/'design/full_done.json').exists():designs(frame,roles,y,out,cfg)
        del frame,roles,y
        if args.prepare_only:
            status='PREPARED'
        else:
            (out/'logs').mkdir(exist_ok=True)
            for gpu,arch in enumerate(['tabm','cnn'] if cfg['include_neural'] else []):
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
                handle=open(out/'logs'/f'{arch}.log','a',encoding='utf-8',buffering=1);handles.append(handle)
                command=[sys.executable,'-u','-m','s6e11_v6.run','--worker',arch,'--out',str(out)]
                if args.smoke:command.append('--smoke')
                processes.append(subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT))
            from .trees import run as trees
            from .prepare import additive_bags
            additive_bags(out,cfg)
            for family in ['lightgbm','xgboost','catboost']:
                check_budget();print('CPU residual',family,flush=True);trees(out,family,cfg)
            from .ebm import run as ebm
            check_budget();ebm(out,cfg)
            while any(proc.poll() is None for proc in processes):
                if any(proc.poll() not in [None,0,75] for proc in processes):raise RuntimeError('Neural worker error; inspect logs/')
                time.sleep(2.)
            if any(proc.returncode==75 for proc in processes):raise Paused('Worker checkpointed; resume output')
            assert all(proc.returncode==0 for proc in processes),'Neural worker error; inspect logs/'
            check_budget()
            from .blend import run as blend
            report=blend(out,args.baseline_root,cfg);print(json.dumps(report,indent=2),flush=True)
            status='COMPLETE'
    except Paused as exc:
        status,error='PAUSED',str(exc)
        for proc in processes:proc.wait()
    except Exception:
        status,error='ERROR',traceback.format_exc();print(error,file=sys.stderr,flush=True)
        for proc in processes:
            if proc.poll() is None:proc.terminate()
        for proc in processes:proc.wait()
    finally:
        finished.set();thread.join();dump(session,dict(start=start,heartbeat=time.time()))
        for handle in handles:handle.close()
        dump(out/'status.json',dict(status=status,error=error,no_llm=True,smoke=cfg['smoke'],
             elapsed_session_hours=(time.time()-start)/3600,cumulative_hours=(prior+time.time()-start)/3600,public_auc=None))
        (out/'RUN_SUMMARY.txt').write_text(f'V6 {status}\nNo LLM. Read audit_report.json, frozen_selection.json and logs/.\n'
             'COMPLETE + smoke=false required. PAUSED needs entire output + same inputs in a new session.\n'
             'Main submission may preserve V4 if the challenger fails the selection gate.\n'+(error or ''),encoding='utf-8')
    print('V6 STATUS',status,flush=True)
    return 0 if status in ['COMPLETE','PREPARED'] else 75 if status=='PAUSED' else 1


if __name__=='__main__':raise SystemExit(main())
