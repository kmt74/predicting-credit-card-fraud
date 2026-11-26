"""Run after stopping LONG. Delete only rebuildable design arrays, preserving checkpoints.

CLI: python long_disk_rescue.py [--apply] [--run-root /kaggle/working/long_run]
Notebook: rescue('/kaggle/working/long_run', apply=True)
No training source/config change is required, so existing runtime hashes stay valid.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

ARRAY_NAMES={'train.joblib','apply.joblib','train.npz','apply.npz'}


def active_training():
    """On Kaggle/Linux, refuse cleanup while the LONG subprocess is still running."""
    for entry in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=entry.read_bytes().split(b'\0')
            if b'-m' in args and b's6e11_long.run' in args:
                return entry.parent.name
        except (OSError,PermissionError):
            pass
    return None


def candidates(root):
    root=Path(root)
    if root.is_symlink():raise ValueError('Use a real run directory, not a symlink')
    root=root.resolve(strict=True);designs=root/'designs'
    if not designs.exists():return []
    if designs.is_symlink():raise ValueError('Refusing a symlinked designs directory')
    result=[]
    for folder in designs.iterdir():
        if folder.is_symlink() or not folder.is_dir():continue
        for name in ARRAY_NAMES:
            p=folder/name
            if p.is_symlink() or not p.is_file():continue
            if p.resolve().parent!=folder.resolve():raise ValueError('Unexpected cache path')
            result.append(p)
    return sorted(result)


def rescue(root='/kaggle/working/long_run',apply=False):
    root=Path(root)
    if not root.exists():
        print('Run directory missing. This session may not contain the failed run; attach saved output if available.')
        return
    status=root/'status.json'
    if status.exists():
        try:
            s=json.loads(status.read_text(encoding='utf-8'))
            print('TRAIN STATUS:',s.get('status'),'PHASE:',s.get('phase'))
            print('ORIGINAL TRAIN ERROR:',s.get('error') or '(none recorded)')
        except (ValueError,OSError) as e:print('Cannot read status.json:',e)
    usage=shutil.disk_usage(root);print('FREE BEFORE GiB:',round(usage.free/2**30,3))
    files=candidates(root);size=sum(p.stat().st_size for p in files)
    print('REBUILDABLE ARRAYS:',len(files),'GiB:',round(size/2**30,3))
    if not apply:
        print('Dry run only. Stop training, then use --apply or rescue(..., apply=True).')
        return
    pid=active_training()
    if pid:raise RuntimeError('Stop the LONG training subprocess before cleanup. PID='+pid)
    for p in files:p.unlink()
    print('DELETED CACHE FILES:',len(files))
    print('FREE AFTER GiB:',round(shutil.disk_usage(root).free/2**30,3))
    print('Kept models, predictions, transforms, SQLite studies, roles and runtime contracts.')
    print('Inspect the original training error above before rerunning the same training cell.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-root',default='/kaggle/working/long_run')
    parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    rescue(args.run_root,args.apply)
