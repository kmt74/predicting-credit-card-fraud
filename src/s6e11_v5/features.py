"""Raw/decimal/count/target views. Target statistics use training labels only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .common import Budget, atomic_npz, dump


def raw_views(frame):
    raw, keys = [], []
    for col in frame:
        text = frame[col].astype(str)
        num = pd.to_numeric(text, errors='coerce').to_numpy(dtype=float)
        if np.isfinite(num).mean() > .99:
            num = np.nan_to_num(num, nan=0., posinf=0., neginf=0.)
            raw.extend([num, np.sign(num) * np.log1p(abs(num))])
            integer = np.floor(abs(num))
            raw.extend([integer % 10, np.floor(integer / 10) % 10,
                        np.floor(abs(num) * 10 + 1e-5) % 10,
                        np.floor(abs(num) * 100 + 1e-5) % 10])
            if len(np.unique(num)) > 100:
                keys.append(text)
                for decimals in [0, 1, 2]:
                    keys.append(pd.Series(np.round(num, decimals)).astype(str))
                # Prefixes/suffixes of the exact CSV spelling, no text model.
                digits = text.str.replace(r'[^0-9]', '', regex=True)
                for width in [2, 3, 4]:
                    keys.append(digits.str[:width])
                keys.append(digits.str[-2:])
            else:
                keys.append(text)
        else:
            codes, _ = pd.factorize(text, sort=True)
            raw.append(codes)
            keys.append(text)
            # One-hot, not arbitrary ordinal geometry, for neural raw view.
            if text.nunique() <= 32:
                raw.extend([text.eq(v).to_numpy() for v in sorted(text.unique())])
    # A small, fixed set of interactions rather than a target-driven search.
    pairs = [('merchant_category', 'channel'), ('auth_method', 'device_type'),
             ('card_type', 'is_foreign_transaction'), ('used_vpn', 'ip_country_mismatch'),
             ('is_new_merchant', 'merchant_category'), ('channel', 'time_of_day_hour')]
    for a, b in pairs:
        if a in frame and b in frame:
            keys.append(frame[a].astype(str) + '|' + frame[b].astype(str))
    K = pd.concat(keys, axis=1)
    K.columns = [str(j) for j in range(K.shape[1])]
    return np.column_stack(raw).astype(np.float32), K


def smooth_encode(train_key, yy, apply_key, strength=20.):
    prior = float(np.mean(yy))
    stats = pd.DataFrame({'k': np.asarray(train_key), 'y': yy}).groupby('k').y.agg(['sum', 'count'])
    mean = (stats['sum'] + strength * prior) / (stats['count'] + strength)
    p = pd.Series(np.asarray(apply_key)).map(mean).fillna(prior).to_numpy()
    count = pd.Series(np.asarray(apply_key)).map(stats['count']).fillna(0).to_numpy()
    return np.column_stack([np.log(np.clip(p, 1e-5, 1-1e-5) / np.clip(1-p, 1e-5, 1)), np.log1p(count)])


def make_features(frame, roles, y, out, cfg):
    out = Path(out) / 'features'
    out.mkdir(exist_ok=True)
    raw, keys = raw_views(frame)
    np.save(out / 'raw.npy', raw)
    groups = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    for stage, train_role, apply_roles in [
        ('inner', 'inner_train', ['inner_valid']),
        ('fit', 'fit', ['select', 'audit']), ('full', 'full', ['test'])]:
        if (out / f'{stage}_done.json').exists():
            continue
        Budget().check()
        ix = roles[train_role]
        apply = np.concatenate([roles[r] for r in apply_roles])
        z = np.zeros((len(ix), 2 * keys.shape[1]), np.float32)
        q = np.zeros((len(apply), 2 * keys.shape[1]), np.float32)
        folds = list(GroupKFold(min(5, len(np.unique(groups[ix])))).split(ix, y[ix], groups[ix]))
        for j in range(keys.shape[1]):
            Budget().check()
            col = keys.iloc[:, j].to_numpy()
            for a, b in folds:
                z[b, 2*j:2*j+2] = smooth_encode(col[ix[a]], y[ix[a]], col[ix[b]])
            q[:, 2*j:2*j+2] = smooth_encode(col[ix], y[ix], col[apply])
        tree_train = np.column_stack([raw[ix], z])
        tree_apply = np.column_stack([raw[apply], q])
        # Neural workers fit their own quantiles inside each training fold.
        atomic_npz(out / f'{stage}_train.npz', tree=tree_train, y=y[ix], ids=ix)
        start = 0
        for role in apply_roles:
            n = len(roles[role])
            atomic_npz(out / f'{stage}_{role}.npz', tree=tree_apply[start:start+n],
                       y=y[roles[role]], ids=roles[role])
            start += n
        dump(out / f'{stage}_done.json', dict(rows=len(ix), tree_features=tree_train.shape[1],
                                             neural_features=raw.shape[1], target_encoding='5 grouped folds'))
