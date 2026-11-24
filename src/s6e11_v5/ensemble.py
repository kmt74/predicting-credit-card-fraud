import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .common import atomic_npz, dump, logodds, metrics


def collect(out):
    out = Path(out)
    roles = np.load(out / 'roles.npz')
    n = len(roles['select'])
    names, s, a, t = [], [], [], []
    if (out / 'anchors.npz').exists():
        z = np.load(out / 'anchors.npz')
        names.append('v4_logistic_rank_a0.5')
        s.append(logodds(z['select']))
        a.append(logodds(z['audit']))
        t.append(logodds(z['test']))
    for name in ['lightgbm', 'xgboost', 'catboost', 'glm', 'resnet', 'periodic']:
        f = np.load(out / name / 'fit_predictions.npz')
        q = np.load(out / name / 'full_predictions.npz')
        assert np.array_equal(f['ids'], np.concatenate([roles['select'], roles['audit']]))
        assert np.array_equal(q['ids'], roles['test'])
        if name in ['resnet', 'periodic']:
            for alpha in [0., .5, 1.]:
                dev = (1-alpha) * f['fold'] + alpha * f['refit']
                test = (1-alpha) * q['fold'] + alpha * q['refit']
                names.append(f'{name}_a{alpha}')
                s.append(dev[:n]); a.append(dev[n:]); t.append(test)
        else:
            names.append(name)
            s.append(f['score'][:n]); a.append(f['score'][n:]); t.append(q['score'])
    S, A, T = [np.column_stack(x) for x in [s, a, t]]
    assert all(np.isfinite(x).all() for x in [S, A, T])
    return names, S, A, T


def transform_rank(reference, values):
    out = np.empty_like(values)
    for j in range(values.shape[1]):
        r = np.sort(reference[:, j])
        rank = (np.searchsorted(r, values[:, j], side='left') +
                np.searchsorted(r, values[:, j], side='right')) / 2
        out[:, j] = logit(np.clip((rank + .5) / (len(r) + 1), 1e-5, 1-1e-5))
    return out


def fit_meta(train, y, apply, c, space):
    if space == 'rank':
        train0 = train
        train, apply = transform_rank(train0, train0), transform_rank(train0, apply)
    scaler = StandardScaler().fit(train)
    model = LogisticRegression(C=c, solver='lbfgs', max_iter=1000, tol=1e-7).fit(scaler.transform(train), y)
    return model.decision_function(scaler.transform(apply)), dict(
        coef=model.coef_[0].tolist(), intercept=float(model.intercept_[0]),
        mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), C=c, space=space)


def apply_meta(reference, values, spec):
    if spec['space'] == 'rank':
        values = transform_rank(reference, values)
    return ((values - np.asarray(spec['mean'])) / np.asarray(spec['scale'])) @ np.asarray(spec['coef']) + spec['intercept']


def submission(out, name, scores, roles):
    sample = pd.read_csv(Path(out) / 'sample_submission.csv')
    p = expit(scores)
    assert len(p) == len(sample) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert np.array_equal(sample.id.to_numpy(), roles['test_ids']) and sample.id.is_unique
    sample['is_fraud'] = p
    sample.to_csv(Path(out) / name, index=False, float_format='%.10f')


def run(out, cfg):
    out = Path(out)
    roles = np.load(out / 'roles.npz')
    names, S, A, T = collect(out)
    yy = roles['y'][roles['select']]
    folds = list(StratifiedGroupKFold(cfg['folds'], shuffle=True, random_state=cfg['seed'] + 99)
                 .split(S, yy, roles['groups'][roles['select']]))
    records = [dict(name=name, select_cv_auc=float(roc_auc_score(yy, S[:, j])),
                    kind='single', index=j) for j, name in enumerate(names)]
    for space in ['logit', 'rank']:
        for c in [.001, .01, .1, 1.]:
            oof = np.full(len(yy), np.nan)
            for a, b in folds:
                oof[b], _ = fit_meta(S[a], yy[a], S[b], c, space)
            records.append(dict(name=f'stack_{space}_C{c}', kind='stack', C=c, space=space,
                                select_cv_auc=float(roc_auc_score(yy, oof))))
    # Also test fixed, reproducible anchor blends; public scores are never inputs.
    anchor = 0 if names[0] == 'v4_logistic_rank_a0.5' else names.index('lightgbm')
    for j, name in enumerate(names):
        if j == anchor:
            continue
        for w in [.1, .25, .5, .75]:
            score = (1-w) * S[:, anchor] + w * S[:, j]
            records.append(dict(name=f'blend_{name}_w{w}', kind='blend', index=j, weight=w,
                                select_cv_auc=float(roc_auc_score(yy, score))))
    records.sort(key=lambda r: r['select_cv_auc'], reverse=True)
    selected = records[0]
    challenger = next(r for r in records if r['kind'] == 'stack')
    anchor_record = next(r for r in records if r['kind'] == 'single' and r['index'] == anchor)
    if selected['select_cv_auc'] - anchor_record['select_cv_auc'] < 1e-5:
        selected = anchor_record

    def finalize(record):
        if record['kind'] == 'single':
            return dict(**record, spec=None)
        if record['kind'] == 'blend':
            return dict(**record, spec=None)
        _, spec = fit_meta(S, yy, S, record['C'], record['space'])
        return dict(**record, spec=spec)

    frozen_path = out / 'frozen_selection.json'
    frozen = dict(selected=finalize(selected), challenger=finalize(challenger), names=names,
                  anchor_index=anchor, selection='SELECT CV; AUDIT not used to choose weights',
                  audit_is_reused=True, no_llm=True)
    if frozen_path.exists():
        assert json.loads(frozen_path.read_text()) == frozen, 'Frozen selection changed on resume'
    else:
        dump(frozen_path, frozen)
    pd.DataFrame(records).to_csv(out / 'selection_metrics.csv', index=False)

    def score(record, values):
        if record['kind'] == 'single':
            return values[:, record['index']]
        if record['kind'] == 'blend':
            return (1-record['weight']) * values[:, anchor] + record['weight'] * values[:, record['index']]
        return apply_meta(S, values, record['spec'])

    # First audit evaluation happens only after the exact policy is saved.
    ya = roles['y'][roles['audit']]
    p = score(frozen['selected'], A)
    base = A[:, anchor]
    report = dict(selected=frozen['selected']['name'], audit=metrics(ya, p), anchor=metrics(ya, base),
                  limitation='AUDIT reused in V3/V4; conditional internal evidence, not a fresh external test',
                  public_auc=None, target_public_auc=.9555)
    rng = np.random.default_rng(cfg['seed'])
    pos, neg = np.flatnonzero(ya), np.flatnonzero(ya == 0)
    diffs = []
    for _ in range(cfg['bootstrap']):
        ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs.append(roc_auc_score(ya[ix], p[ix]) - roc_auc_score(ya[ix], base[ix]))
    report['paired_stratified_bootstrap_delta_ci95'] = np.quantile(diffs, [.025, .975]).tolist()
    report['audit_delta_auc'] = report['audit']['auc'] - report['anchor']['auc']
    dump(out / 'audit_report.json', report)
    pd.DataFrame(S, columns=names).corr(method='spearman').to_csv(out / 'select_correlations.csv')
    atomic_npz(out / 'prediction_bank.npz', select=S, audit=A, test=T, names=np.array(names),
               select_ids=roles['train_ids'][roles['select']], audit_ids=roles['train_ids'][roles['audit']],
               test_ids=roles['test_ids'])
    submission(out, 'submission.csv', score(frozen['selected'], T), roles)
    submission(out, 'submission_challenger.csv', score(frozen['challenger'], T), roles)
    submission(out, 'submission_anchor.csv', T[:, anchor], roles)
    for j, name in enumerate(names):
        submission(out, 'submission_' + name.replace('.', 'p') + '.csv', T[:, j], roles)
    return report
