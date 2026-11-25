import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8', newline='\n')
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def hash_object(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def atomic_npz(path, **arrays):
    with open(str(path)+'.tmp', 'wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(str(path)+'.tmp', path)


def logodds(p):
    return logit(np.clip(p, 1e-7, 1-1e-7))


class Paused(Exception):
    pass


def check_budget():
    if time.time() >= float(os.environ.get('V6_DEADLINE', 'inf')):
        raise Paused('Session deadline; resume the full v6_run output')


def config(smoke=False):
    return dict(revision='6.2',seed=314159, no_llm=True, smoke=smoke, include_neural=False, inner_folds=2 if smoke else 5,
                smoothing=[10] if smoke else [5, 50, 200], glm_C=.3,
                nn_trials=2 if smoke else 24, nn_epochs=2 if smoke else 80,
                nn_patience=2 if smoke else 10, nn_min_epochs=1 if smoke else 8,
                batch=128 if smoke else 2048, predict_batch=2048 if smoke else 4096,
                checkpoint_steps=4 if smoke else 200, bags=[20] if smoke else [20, 100],
                tree_trials=2 if smoke else 24, tree_seconds=30 if smoke else 1800,
                tree_rounds=40 if smoke else 5000, tree_patience=8 if smoke else 180,
                meta_folds=2 if smoke else 5, bootstrap=20 if smoke else 400,
                promotion_delta=.00015, min_positive_fraction=.8,
                ebm_trials=2 if smoke else 4, ebm_rounds=20 if smoke else 1500,
                threads=2, tabm_k=4 if smoke else 32,
                encoding_policies=['scaled'] if smoke else ['fixed','scaled'],
                margin_folds=2 if smoke else 3,screen_rounds=24 if smoke else 1800,
                screen_seconds=120 if smoke else 3600,shortlist=2,
                search_trials=2 if smoke else 16,search_seconds=30 if smoke else 1800,
                confirmation_folds=2 if smoke else 3,confirmation_trials=1 if smoke else 4,
                sampling_bags=1 if smoke else 3,meta_inner_folds=2 if smoke else 3,
                meta_optimization_rows=1500 if smoke else 60000)
