"""Independent raw/digit/count/TE boosters, not residuals on a GLM offset."""
import json
import time
from pathlib import Path

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score

from .common import Budget, atomic_npz, dump, logodds


def parameters(t, family):
    if family == 'lightgbm':
        depth = t.suggest_int('max_depth', 2, 9)
        return dict(max_depth=depth, num_leaves=t.suggest_int('num_leaves', 3, min(128, 2**depth)),
                    learning_rate=t.suggest_float('learning_rate', .015, .10, log=True),
                    min_child_samples=t.suggest_int('min_child_samples', 50, 1500, log=True),
                    reg_lambda=t.suggest_float('reg_lambda', .1, 100., log=True),
                    reg_alpha=t.suggest_float('reg_alpha', 1e-4, 10., log=True),
                    colsample_bytree=t.suggest_float('colsample_bytree', .5, 1.),
                    subsample=t.suggest_float('subsample', .65, 1.), subsample_freq=1,
                    max_bin=t.suggest_categorical('max_bin', [127, 255, 511]))
    if family == 'xgboost':
        return dict(max_depth=t.suggest_int('max_depth', 3, 8),
                    learning_rate=t.suggest_float('learning_rate', .015, .12, log=True),
                    min_child_weight=t.suggest_float('min_child_weight', 10., 400., log=True),
                    reg_lambda=t.suggest_float('reg_lambda', .5, 100., log=True),
                    reg_alpha=t.suggest_float('reg_alpha', 1e-4, 10., log=True),
                    colsample_bytree=t.suggest_float('colsample_bytree', .5, 1.),
                    subsample=t.suggest_float('subsample', .65, 1.),
                    max_bin=t.suggest_categorical('max_bin', [128, 256, 512]))
    return dict(depth=t.suggest_int('depth', 4, 8),
                learning_rate=t.suggest_float('learning_rate', .015, .10, log=True),
                l2_leaf_reg=t.suggest_float('l2_leaf_reg', 1., 100., log=True),
                random_strength=t.suggest_float('random_strength', .01, 5., log=True),
                bagging_temperature=t.suggest_float('bagging_temperature', 0., 2.),
                border_count=t.suggest_categorical('border_count', [64, 128, 254]))


def fit(family, params, x, y, cfg, seed, rounds, valid=None):
    if family == 'lightgbm':
        import lightgbm as lgb
        model = lgb.LGBMClassifier(**params, n_estimators=rounds, n_jobs=cfg['threads'],
                                   random_state=seed, verbosity=-1)
        options = {} if valid is None else dict(eval_set=[valid], eval_metric='auc',
                                                callbacks=[lgb.early_stopping(cfg['tree_patience'], verbose=False)])
        model.fit(x, y, **options)
        count = model.best_iteration_ if valid is not None else rounds
    elif family == 'xgboost':
        from xgboost import XGBClassifier
        options = {} if valid is None else dict(early_stopping_rounds=cfg['tree_patience'])
        model = XGBClassifier(**params, **options, n_estimators=rounds, n_jobs=cfg['threads'],
                              random_state=seed, tree_method='hist', eval_metric='auc')
        model.fit(x, y, **({} if valid is None else dict(eval_set=[valid], verbose=False)))
        count = model.best_iteration + 1 if valid is not None else rounds
    else:
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(**params, iterations=rounds, thread_count=cfg['threads'],
                                   random_seed=seed, loss_function='Logloss', eval_metric='AUC',
                                   verbose=False, allow_writing_files=False)
        model.fit(x, y, **({} if valid is None else dict(eval_set=valid,
                  early_stopping_rounds=cfg['tree_patience'], use_best_model=True)))
        count = model.tree_count_
    return model, int(count)


def run(out, family, cfg):
    root = Path(out) / family
    root.mkdir(exist_ok=True)
    budget = Budget()
    if not (root / 'chosen.json').exists():
        a = np.load(Path(out) / 'features/inner_train.npz')
        b = np.load(Path(out) / 'features/inner_inner_valid.npz')
        study = optuna.create_study(study_name=family, direction='maximize',
                                   storage='sqlite:///' + str((root / 'optuna.db').resolve()).replace('\\', '/'),
                                   sampler=optuna.samplers.TPESampler(seed=cfg['seed']), load_if_exists=True)
        # A killed CPU trial is retried as a new trial; completed trials are retained.
        for trial in study.trials:
            if trial.state == optuna.trial.TrialState.RUNNING:
                study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        elapsed = sum(t.user_attrs.get('seconds', 0.) for t in study.trials)
        while len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]) < cfg['tree_trials']:
            budget.check()
            if elapsed >= cfg['tree_seconds'] and study.best_trials:
                break
            t = study.ask()
            params = parameters(t, family)
            begin = time.monotonic()
            model, rounds = fit(family, params, a['tree'], a['y'], cfg, cfg['seed'],
                                cfg['tree_rounds'], valid=(b['tree'], b['y']))
            score = roc_auc_score(b['y'], model.predict_proba(b['tree'])[:, 1])
            duration = time.monotonic() - begin
            t.set_user_attr('seconds', duration)
            t.set_user_attr('rounds', rounds)
            study.tell(t, score)
            elapsed += duration
        best = study.best_trial
        params = dict(best.params)
        if family == 'lightgbm':
            params['subsample_freq'] = 1
        dump(root / 'chosen.json', dict(params=params, rounds=best.user_attrs['rounds'],
                                        inner_auc=best.value, trials=len(study.trials),
                                        selection='Inner FIT only'))
    chosen = json.loads((root / 'chosen.json').read_text())
    for stage, roles in [('fit', ['select', 'audit']), ('full', ['test'])]:
        result = root / f'{stage}_predictions.npz'
        if result.exists():
            continue
        a = np.load(Path(out) / f'features/{stage}_train.npz')
        apply = [np.load(Path(out) / f'features/{stage}_{r}.npz') for r in roles]
        all_scores = []
        for bag in cfg['bags']:
            budget.check()
            path = root / f'{stage}_b{bag}.npz'
            if not path.exists():
                model, _ = fit(family, chosen['params'], a['tree'], a['y'], cfg, bag, chosen['rounds'])
                pred = np.concatenate([logodds(model.predict_proba(d['tree'])[:, 1]) for d in apply])
                atomic_npz(path, score=pred)
                # Full-data models remain loadable for later inference.
                if stage == 'full':
                    if family == 'catboost':
                        model.save_model(str(root / f'model_b{bag}.cbm'))
                    elif family == 'xgboost':
                        model.save_model(str(root / f'model_b{bag}.ubj'))
                    else:
                        model.booster_.save_model(str(root / f'model_b{bag}.txt'))
            all_scores.append(np.load(path)['score'])
        atomic_npz(result, score=np.mean(all_scores, axis=0), ids=np.concatenate([d['ids'] for d in apply]))
    dump(root / 'status.json', dict(status='COMPLETE', family=family))
