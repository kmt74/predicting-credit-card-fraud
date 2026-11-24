import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def hash_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def logodds(p):
    return logit(np.clip(p, 1e-7, 1 - 1e-7))


def metrics(y, score):
    return dict(auc=float(roc_auc_score(y, score)),
                ap=float(average_precision_score(y, score)),
                logloss=float(log_loss(y, expit(score), labels=[0, 1])))


class Paused(Exception):
    pass


class Budget:
    """Each process has its own deadline; driver gives all workers the same end."""
    def __init__(self, deadline=None):
        self.deadline = float(deadline or os.environ.get('V5_DEADLINE', 'inf'))

    def check(self):
        if time.time() >= self.deadline:
            raise Paused('Session budget reached; resume the same run.')


def atomic_npz(path, **arrays):
    path = Path(path)
    with open(str(path) + '.tmp', 'wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(str(path) + '.tmp', path)


def config(smoke=False):
    return dict(seed=314159, smoke=smoke, no_llm=True,
                nn_trials=2 if smoke else 40, nn_epochs=2 if smoke else 100,
                nn_min_epochs=1 if smoke else 10, nn_patience=2 if smoke else 12,
                nn_tune_rows=1200 if smoke else 240000,
                nn_batch=256 if smoke else 4096, predict_batch=8192,
                checkpoint_steps=2 if smoke else 100, folds=2 if smoke else 5,
                bags=[20] if smoke else [20, 100],
                tree_trials=2 if smoke else 32, tree_seconds=60 if smoke else 2400,
                tree_rounds=50 if smoke else 5000, tree_patience=10 if smoke else 200,
                bootstrap=50 if smoke else 500, threads=2 if smoke else 4)
