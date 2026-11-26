import hashlib,json,os,shutil,time
from pathlib import Path
import numpy as np


class Paused(RuntimeError):pass


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');os.replace(tmp,path)


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def save_npz(path,**values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    os.replace(tmp,path)


def read_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def check(cfg):
    if time.time()>=float(os.environ.get('TABULAR_DEADLINE','inf')):raise Paused('Session time cap; rerun same config to resume')
    free=shutil.disk_usage(cfg['out']).free/2**30
    if free<cfg['min_free_gb']:raise Paused(f'Disk reserve reached ({free:.2f} GiB free); preserve output and free space before resume')


def save_torch(path,value,cfg):
    import torch
    # Reserve permits a final checkpoint after the soft time/disk guard fired.
    if shutil.disk_usage(cfg['out']).free<64*2**20:raise Paused('Not enough space to write even an emergency checkpoint')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    torch.save(value,tmp);os.replace(tmp,path)


def defaults(smoke=False):
    return dict(revision='tabular-local-1.0',smoke=smoke,seed=2026,
        families=['tabicl','tabm_ple','tabm_periodic','ft_transformer'],
        folds=2 if smoke else 3,seeds=[20] if smoke else [20,100],
        epochs=2 if smoke else 80,patience=2 if smoke else 12,batch=128 if smoke else 1024,
        predict_batch=256 if smoke else 4096,trials=1 if smoke else 3,
        context_sizes=[128] if smoke else [32768,65536],context_bags=1 if smoke else 2,
        estimators=1 if smoke else 4,query_batch=32 if smoke else 1024,
        min_free_gb=.05 if smoke else 1.,threads=2,session_hours=10.,
        tabicl_checkpoint=None,tabh2o_dir=None,allow_weight_download=True,
        # Foundation context models do ICL, not gradient fine-tuning.
        foundation_finetune=False)
