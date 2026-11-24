"""An additive digit/value encoding model as a cheap additional view."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .common import Budget, atomic_npz, dump


def run(out, cfg):
    root = Path(out) / 'glm'
    root.mkdir(exist_ok=True)
    budget = Budget()
    if not (root / 'chosen.json').exists():
        a = np.load(Path(out) / 'features/inner_train.npz')
        b = np.load(Path(out) / 'features/inner_inner_valid.npz')
        records = []
        for c in [.001, .01, .1, 1., 10.]:
            budget.check()
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000, tol=1e-6))
            with threadpool_limits(limits=cfg['threads']):
                model.fit(a['tree'], a['y'])
            records.append(dict(C=c, inner_auc=float(roc_auc_score(b['y'], model.decision_function(b['tree'])))))
        dump(root / 'trials.json', records)
        dump(root / 'chosen.json', max(records, key=lambda r: r['inner_auc']))
    chosen = json.loads((root / 'chosen.json').read_text())
    for stage, roles in [('fit', ['select', 'audit']), ('full', ['test'])]:
        if (root / f'{stage}_predictions.npz').exists():
            continue
        budget.check()
        a = np.load(Path(out) / f'features/{stage}_train.npz')
        model = make_pipeline(StandardScaler(), LogisticRegression(C=chosen['C'], max_iter=1000, tol=1e-6))
        with threadpool_limits(limits=cfg['threads']):
            model.fit(a['tree'], a['y'])
        apply = [np.load(Path(out) / f'features/{stage}_{r}.npz') for r in roles]
        atomic_npz(root / f'{stage}_predictions.npz', score=np.concatenate([
            model.decision_function(d['tree']) for d in apply]), ids=np.concatenate([d['ids'] for d in apply]))
        if stage == 'full':
            joblib.dump(model, root / 'model.joblib')
    dump(root / 'status.json', dict(status='COMPLETE'))
