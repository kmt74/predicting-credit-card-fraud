"""LONG input loader; direct files win over nested diagnostic copies."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, GroupKFold

from s6e11_v6.core import atomic_npz, digest, dump, hash_object

TARGET = 'is_fraud'


def find_one(root, name, required=True):
    # A main artifact and its debug copy are not competing inputs.
    direct = Path(root) / name
    if direct.is_file():
        return direct
    matches = sorted(Path(root).rglob(name))
    if not matches:
        if required:
            raise FileNotFoundError(f'Add Input containing {name} under {root}')
        return None
    if len(matches) > 1:
        hashes = {digest(p) for p in matches}
        if len(hashes) > 1:
            raise ValueError(f'Ambiguous {name}; specify a narrower directory: {matches}')
    return matches[0]


def labels(s):
    y = s.astype(str).str.lower().map({'0': 0, '1': 1, '0.0': 0, '1.0': 1, 'false': 0, 'true': 1})
    assert y.notna().all(), 'Unexpected target labels'
    return y.to_numpy(dtype=np.int64)


def prepare(input_root, competition_root, out, cfg, baseline_root=None):
    """Pin historical role IDs; never guess a split from an incompatible output."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train_path = find_one(competition_root, 'train.csv')
    test_path = find_one(competition_root, 'test.csv')
    sample_path = find_one(competition_root, 'sample_submission.csv')
    tr = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    te = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    sample = pd.read_csv(sample_path)
    cols = [c for c in tr if c not in ['id', TARGET]]
    assert len(cols) == 24 and TARGET in tr and 'id' in tr, 'Wrong competition data'
    assert list(te.columns) == ['id'] + cols
    assert tr.id.is_unique and te.id.is_unique and sample.id.is_unique
    assert set(sample.id.astype(str)) == set(te.id), 'Sample and test IDs differ'
    te = te.set_index('id').loc[sample.id.astype(str)].reset_index()
    y = labels(tr[TARGET])
    ids = tr.id.astype(np.int64).to_numpy()
    groups = pd.util.hash_pandas_object(tr[cols], index=False).to_numpy()
    roles = {}
    anchors = {}
    baseline_hashes = {}
    if cfg['smoke']:
        splitter = StratifiedGroupKFold(5, shuffle=True, random_state=cfg['seed'])
        chunks = [v for _, v in splitter.split(tr, y, groups)]
        roles.update(fit=np.concatenate(chunks[:3]), select=chunks[3], audit=chunks[4])
    else:
        base = Path(baseline_root or input_root)
        ix = pd.Series(np.arange(len(tr)), index=ids)
        for role, name in [('fit', 'oof_fit_v4.csv'), ('select', 'select_predictions.csv'),
                           ('audit', 'audit_predictions.csv')]:
            path = find_one(base, name)
            baseline_hashes[name] = digest(path)
            use = ['id', TARGET] + ([] if role == 'fit' else ['a0.5|logistic_rank'])
            d = pd.read_csv(path, usecols=use)
            assert d.id.is_unique and d.id.isin(ix.index).all()
            roles[role] = ix.loc[d.id].to_numpy()
            assert np.array_equal(labels(d[TARGET]), y[roles[role]])
            if role != 'fit':
                anchors[role] = d['a0.5|logistic_rank'].to_numpy()
        anchor_path = find_one(base, 'submission_logistic_rank.csv')
        baseline_hashes[anchor_path.name] = digest(anchor_path)
        # Component submissions also enter V6's bank, so they are part of resume identity.
        for component in sorted(base.glob('submission_v*.csv')):
            baseline_hashes[component.name] = digest(component)
        s = pd.read_csv(anchor_path).set_index('id')
        anchors['test'] = s.loc[te.id.astype(np.int64), TARGET].to_numpy()
        for p in anchors.values():
            assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    all_roles = np.concatenate([roles[k] for k in ['fit', 'select', 'audit']])
    assert len(all_roles) == len(tr) and len(np.unique(all_roles)) == len(tr)
    for a, b in [('fit', 'select'), ('fit', 'audit'), ('select', 'audit')]:
        assert not np.intersect1d(groups[roles[a]], groups[roles[b]]).size, 'Duplicate-group overlap'
    fit = roles['fit']
    if len(np.unique(groups[fit])) == len(fit):
        it, iv = next(StratifiedKFold(5, shuffle=True, random_state=cfg['seed'] + 1).split(fit,y[fit]))
    else:
        # SGKF's per-group class-balancing loop is very slow on hundreds of thousands of groups.
        it, iv = next(GroupKFold(5, shuffle=True, random_state=cfg['seed'] + 1).split(fit,groups=groups[fit]))
    roles.update(inner_train=fit[it], inner_valid=fit[iv], full=np.arange(len(tr)),
                 test=np.arange(len(tr), len(tr) + len(te)))
    full_y = np.concatenate([y, np.full(len(te), -1)])
    frame = pd.concat([tr[cols], te[cols]], ignore_index=True)
    contract = dict(config=cfg, baseline=baseline_hashes, files={str(p.name): digest(p) for p in
                    [train_path, test_path, sample_path]}, columns=cols,
                    roles_hash=hash_object({k: v.tolist() for k, v in roles.items()}))
    contract_path = out / 'contract.json'
    if contract_path.exists():
        assert json.loads(contract_path.read_text()) == contract, 'Resume contract mismatch'
    else:
        dump(contract_path, contract)
    atomic_npz(out / 'roles.npz', **roles, y=full_y, groups=np.concatenate([
        groups, np.arange(len(te), dtype=np.uint64) + np.uint64(2**63)]),
        train_ids=ids, test_ids=te.id.astype(np.int64).to_numpy())
    if anchors:
        atomic_npz(out / 'anchors.npz', **anchors)
    sample.to_csv(out / 'sample_submission.csv', index=False)
    return frame, roles, full_y


BASELINE_FILES = ('oof_fit_v4.csv', 'select_predictions.csv', 'audit_predictions.csv', 'submission_logistic_rank.csv')


def choose_complete_root(candidates, description):
    candidates=sorted(set(Path(p) for p in candidates))
    # Collapse an embedded debug copy only under an already complete parent.
    authoritative=[p for p in candidates if not any(parent in p.parents for parent in candidates)]
    if len(authoritative)!=1:
        raise ValueError(f'Expected one complete {description} folder; found {authoritative}. Set the explicit root to one version.')
    return authoritative[0]


def resolve_baseline(root):
    root=Path(root)
    if all((root/name).is_file() for name in BASELINE_FILES):return root
    candidates=[p.parent for p in root.rglob(BASELINE_FILES[0])
                if all((p.parent/name).is_file() for name in BASELINE_FILES)]
    if not candidates:
        observed=sorted({p.parent for p in root.rglob(BASELINE_FILES[0])})
        missing={str(p):[name for name in BASELINE_FILES if not (p/name).is_file()] for p in observed}
        raise FileNotFoundError(f'No complete V4 folder under {root}. Missing files by candidate: {missing}')
    return choose_complete_root(candidates,'V4 baseline')


def resolve_competition(root):
    import csv
    candidates=[]
    for p in Path(root).rglob('train.csv'):
        with p.open(encoding='utf-8-sig',newline='') as f:cols=next(csv.reader(f),[])
        if len(cols)==26 and 'is_fraud' in cols and 'amount_usd' in cols and (p.parent/'test.csv').is_file() and (p.parent/'sample_submission.csv').is_file():
            candidates.append(p.parent)
    return choose_complete_root(candidates,'S6E11 competition')
