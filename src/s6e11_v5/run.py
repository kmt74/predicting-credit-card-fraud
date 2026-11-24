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

from .common import Budget, Paused, config, digest, dump


def runtime_contract(out):
    code = {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}
    versions = {name: importlib.metadata.version(name) for name in
                ['numpy', 'pandas', 'scikit-learn', 'scipy', 'torch', 'optuna', 'lightgbm', 'catboost', 'xgboost']}
    value = dict(code=code, versions=versions, no_llm=True)
    path = out / 'runtime_contract.json'
    if path.exists():
        assert json.loads(path.read_text()) == value, 'Code/library versions changed: use the original notebook/environment or a new run directory'
    else:
        dump(path, value)


def worker(args, cfg):
    root = Path(args.out)
    try:
        from .neural import run
        run(root, args.worker, dict(cfg, threads=1))
        return 0
    except Paused as exc:
        dump(root / args.worker / 'status.json', dict(status='PAUSED', reason=str(exc)))
        return 75
    except Exception:
        dump(root / args.worker / 'status.json', dict(status='ERROR', traceback=traceback.format_exc()))
        raise


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--input-root', default='/kaggle/input')
    p.add_argument('--competition-root', default='/kaggle/input/competitions/playground-series-s6e11')
    p.add_argument('--baseline-root')
    p.add_argument('--out', default='/kaggle/working/v5_run')
    p.add_argument('--resume-from')
    p.add_argument('--session-hours', type=float, default=10.5)
    p.add_argument('--total-hours', type=float, default=28.)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--cpu-ok', action='store_true')
    p.add_argument('--worker', choices=['resnet', 'periodic'])
    args = p.parse_args(argv)
    cfg = config(args.smoke)
    if args.worker:
        return worker(args, cfg)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.resume_from and not (out / 'contract.json').exists():
        previous = Path(args.resume_from).resolve()
        assert previous != out and (previous / 'contract.json').exists()
        shutil.copytree(previous, out, dirs_exist_ok=True)
    start = time.time()
    history = out / 'sessions'
    history.mkdir(exist_ok=True)
    prior = sum(max(0., d['heartbeat'] - d['start']) for d in
                [json.loads(f.read_text()) for f in history.glob('*.json')])
    duration = min(args.session_hours * 3600, args.total_hours * 3600 - prior)
    deadline = start + max(0., duration - 180.)  # Reserve time to flush and package output.
    os.environ['V5_DEADLINE'] = str(deadline)
    session_path = history / f'{time.time_ns()}.json'
    finished = threading.Event()

    def heartbeat():
        ticks = 0
        while not finished.is_set():
            dump(session_path, dict(start=start, heartbeat=time.time()))
            if ticks % 6 == 0:
                progress = {name: len(list((out / name).glob('trial_*/metrics.json')))
                            for name in ['resnet', 'periodic']}
                print(f'Elapsed {(time.time()-start)/3600:.2f}h | completed NN tuning trials: {progress}', flush=True)
            ticks += 1
            finished.wait(10.)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    workers = []
    handles = []
    status, error = 'RUNNING', None
    dump(out / 'status.json', dict(status=status, no_llm=True, smoke=cfg['smoke']))
    try:
        import torch
        if not cfg['smoke'] and not args.cpu_ok:
            assert torch.cuda.device_count() >= 2, 'Choose Kaggle GPU T4 x2 for FULL, or explicitly --cpu-ok'
        runtime_contract(out)
        Budget().check()
        from .data import prepare
        from .features import make_features
        if not (out / 'features/full_done.json').exists():
            frame, roles, y = prepare(args.input_root, args.competition_root, out, cfg, args.baseline_root)
            Budget().check()
            make_features(frame, roles, y, out, cfg)
            del frame, roles, y
        else:
            assert json.loads((out / 'contract.json').read_text())['config'] == cfg
            # Revalidate raw inputs and baseline on every resume, even with cached features.
            frame, roles, y = prepare(args.input_root, args.competition_root, out, cfg, args.baseline_root)
            del frame, roles, y
        (out / 'logs').mkdir(exist_ok=True)
        for gpu, architecture in enumerate(['resnet', 'periodic']):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            handle = open(out / 'logs' / f'{architecture}.log', 'a', encoding='utf-8', buffering=1)
            handles.append(handle)
            cmd = [sys.executable, '-u', '-m', 's6e11_v5.run', '--worker', architecture, '--out', str(out)]
            if cfg['smoke']:
                cmd.append('--smoke')
            workers.append(subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT))
        # CPU boosters use two threads while each GPU worker uses one CPU thread.
        from .trees import run as trees
        from .glm import run as glm
        cpu_cfg = dict(cfg, threads=min(2, cfg['threads']))
        for family in ['lightgbm', 'xgboost', 'catboost']:
            Budget().check()
            print(f'CPU stage: {family}', flush=True)
            trees(out, family, cpu_cfg)
        glm(out, cpu_cfg)
        while any(proc.poll() is None for proc in workers):
            if any(proc.poll() not in [None, 0, 75] for proc in workers):
                raise RuntimeError('GPU worker failed. Read logs/resnet.log and logs/periodic.log')
            time.sleep(2.)
        if any(proc.returncode == 75 for proc in workers):
            raise Paused('GPU worker checkpointed. Resume the entire v5_run output.')
        assert all(proc.returncode == 0 for proc in workers), 'Worker error: read logs'
        Budget().check()
        from .ensemble import run as ensemble
        report = ensemble(out, cfg)
        print(json.dumps(report, indent=2), flush=True)
        status = 'COMPLETE'
    except Paused as exc:
        status, error = 'PAUSED', str(exc)
        # Other workers have the same deadline and save a checkpoint before exit.
        for proc in workers:
            proc.wait()
    except Exception:
        status, error = 'ERROR', traceback.format_exc()
        for proc in workers:
            if proc.poll() is None:
                proc.terminate()
        for proc in workers:
            proc.wait()
        print(error, file=sys.stderr, flush=True)
    finally:
        finished.set()
        thread.join()
        dump(session_path, dict(start=start, heartbeat=time.time()))
        for handle in handles:
            handle.close()
        dump(out / 'status.json', dict(status=status, error=error, no_llm=True, smoke=cfg['smoke'],
             elapsed_session_hours=(time.time()-start)/3600, cumulative_hours=(prior+time.time()-start)/3600,
             public_auc=None, target_public_auc=.9555))
        (out / 'RUN_SUMMARY.txt').write_text(
            f'V5 {status}\nNO LLM; from-scratch tabular networks + digit/value/count/TE boosters.\n'
            'Only COMPLETE produces a new submission.csv.\n'
            'PAUSED: Add Input this entire v5_run folder, retain competition and V4 output, rerun unchanged.\n'
            'SMOKE runs check the pipeline and cannot support any full-data score claim.\n'
            f'{error or ""}\n', encoding='utf-8')
    print(f'V5 STATUS: {status} | {out}', flush=True)
    return 0 if status == 'COMPLETE' else 75 if status == 'PAUSED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
