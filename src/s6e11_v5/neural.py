"""Two small supervised tabular networks trained from scratch. No LLM code."""
import copy
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import joblib
import optuna
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import QuantileTransformer
from torch import nn
from torch.nn import functional as F

from .common import Budget, Paused, atomic_npz, dump


class EnsembleLinear(nn.Module):
    """Shared weight matrix with trainable per-member input/output factors."""
    def __init__(self, din, dout, members):
        super().__init__()
        self.shared = nn.Linear(din, dout, bias=False)
        self.input_scale = nn.Parameter(torch.empty(members, din).bernoulli_(.5).mul_(2).sub_(1))
        self.output_scale = nn.Parameter(torch.ones(members, dout))
        self.bias = nn.Parameter(torch.zeros(members, dout))

    def forward(self, x):
        return self.shared(x * self.input_scale) * self.output_scale + self.bias


class Block(nn.Module):
    def __init__(self, width, dropout, members=1):
        super().__init__()
        linear = nn.Linear if members == 1 else lambda a, b: EnsembleLinear(a, b, members)
        self.layers = nn.Sequential(nn.LayerNorm(width), linear(width, width * 2),
                                    nn.SiLU(), nn.Dropout(dropout), linear(width * 2, width),
                                    nn.Dropout(dropout))

    def forward(self, x):
        return x + self.layers(x)


class TabularNet(nn.Module):
    def __init__(self, dimensions, params, architecture):
        super().__init__()
        self.architecture = architecture
        self.members = params.get('members', 1)
        if architecture == 'periodic':
            self.frequencies = nn.Parameter(torch.randn(dimensions, params['frequencies']) * params['frequency_scale'])
            dimensions *= 2 * params['frequencies'] + 1
        linear = nn.Linear if self.members == 1 else lambda a, b: EnsembleLinear(a, b, self.members)
        self.body = nn.Sequential(linear(dimensions, params['width']),
                                  *[Block(params['width'], params['dropout'], self.members) for _ in range(params['blocks'])],
                                  nn.LayerNorm(params['width']), nn.SiLU(), linear(params['width'], 1))

    def forward(self, x):
        if self.architecture == 'periodic':
            phase = 2 * math.pi * x.unsqueeze(-1) * self.frequencies
            x = torch.cat([x, torch.sin(phase).flatten(1), torch.cos(phase).flatten(1)], dim=1)
        if self.members > 1:
            x = x.unsqueeze(1).expand(-1, self.members, -1)
        return self.body(x).squeeze(-1)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_torch(path, value):
    torch.save(value, str(path) + '.tmp')
    os.replace(str(path) + '.tmp', path)


@torch.no_grad()
def predict(model, x, device, batch=8192):
    model.eval()
    result = []
    for start in range(0, len(x), batch):
        xx = torch.as_tensor(x[start:start+batch], device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            score = model(xx)
        if score.ndim == 2:
            score = torch.logit(score.float().sigmoid().mean(dim=1).clamp(1e-7, 1-1e-7))
        result.append(score.float().cpu().numpy())
    return np.concatenate(result)


def train(x, y, params, architecture, cfg, folder, seed, epochs, valid=None, budget=None):
    """Resume at the next optimizer step, including dropout RNG and AMP scaler."""
    budget = budget or Budget()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    seed_all(seed)
    torch.set_num_threads(cfg['threads'])
    model = TabularNet(x.shape[1], params, architecture).to(device)
    with torch.no_grad():
        prior = float(np.clip(np.mean(y), 1e-5, 1-1e-5))
        model.body[-1].bias.fill_(math.log(prior / (1-prior)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    batch = cfg['nn_batch']
    steps = math.ceil(len(y) / batch)
    state = dict(epoch=0, batch=0, best_auc=-1., best_epoch=0, stale=0, history=[], done=False)
    last = folder / 'last.pt'
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        assert saved['params'] == params and saved['epochs'] == epochs and saved['seed'] == seed
        assert saved['shape'] == list(x.shape) and saved['architecture'] == architecture
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        state = saved['state']
        torch.set_rng_state(saved['rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    print(f'{architecture} {folder.name}: rows={len(y)} epochs={epochs} resume_epoch={state["epoch"]}', flush=True)

    def checkpoint():
        save_torch(last, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scaler=scaler.state_dict(), state=copy.deepcopy(state), params=params,
                             epochs=epochs, seed=seed, shape=list(x.shape), architecture=architecture,
                             rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if device.type == 'cuda' else None))

    try:
        while state['epoch'] < epochs and not state['done']:
            epoch = state['epoch']
            order = np.random.default_rng(seed + epoch * 1009).permutation(len(y))
            model.train()
            for b in range(state['batch'], steps):
                budget.check()
                ix = order[b*batch:(b+1)*batch]
                xx = torch.as_tensor(x[ix], device=device)
                yy = torch.as_tensor(y[ix], dtype=torch.float32, device=device)
                progress = (epoch * steps + b) / max(1, cfg['nn_epochs'] * steps - 1)
                lr = params['lr'] * (.1 + .9 * (1 + math.cos(math.pi * progress)) / 2)
                for group in optimizer.param_groups:
                    group['lr'] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                    score = model(xx)
                    targets = yy if score.ndim == 1 else yy[:, None].expand_as(score)
                    loss = F.binary_cross_entropy_with_logits(score.float(), targets)
                    if score.ndim == 2:
                        score = score.mean(dim=1)
                    if params['pairwise']:
                        pos, neg = score[yy > .5].float()[:128], score[yy < .5].float()[:256]
                        if len(pos) and len(neg):
                            loss = loss + params['pairwise'] * F.softplus(neg[None, :] - pos[:, None]).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                scaler.step(optimizer)
                scaler.update()
                state['batch'] = b + 1
                if state['batch'] % cfg['checkpoint_steps'] == 0:
                    checkpoint()
            state['epoch'] += 1
            state['batch'] = 0
            if valid is not None:
                auc = float(roc_auc_score(valid[1], predict(model, valid[0], device)))
                state['history'].append(dict(epoch=state['epoch'], auc=auc))
                if state['epoch'] == 1 or state['epoch'] % 5 == 0:
                    print(f'{folder.name}: epoch={state["epoch"]} inner_AUC={auc:.7f}', flush=True)
                if state['epoch'] >= min(cfg['nn_min_epochs'], epochs):
                    if auc > state['best_auc'] + 1e-6:
                        state.update(best_auc=auc, best_epoch=state['epoch'], stale=0)
                        save_torch(folder / 'best.pt', model.state_dict())
                    else:
                        state['stale'] += 1
                    if state['stale'] >= cfg['nn_patience']:
                        state['done'] = True
            checkpoint()
        state['done'] = True
        checkpoint()
    except Paused:
        checkpoint()
        raise
    if valid is not None:
        model.load_state_dict(torch.load(folder / 'best.pt', map_location=device, weights_only=True))
    dump(folder / 'metrics.json', state)
    return model, state


def sample_params(trial, architecture, smoke):
    p = dict(width=trial.suggest_categorical('width', [32, 64] if smoke else [192, 256, 384, 512]),
             blocks=trial.suggest_int('blocks', 1 if smoke else 2, 2 if smoke else 5),
             dropout=trial.suggest_float('dropout', .0, .4),
             lr=trial.suggest_float('lr', 1e-4, 3e-3, log=True),
             weight_decay=trial.suggest_float('weight_decay', 1e-6, .05, log=True),
             pairwise=trial.suggest_categorical('pairwise', [0., .05, .15]))
    if architecture == 'periodic':
        p.update(frequencies=trial.suggest_categorical('frequencies', [4, 8, 16]),
                 frequency_scale=trial.suggest_float('frequency_scale', .03, 1., log=True))
    else:
        p['members'] = trial.suggest_categorical('members', [1] if smoke else [1, 4, 8])
    return p


def run(out, architecture, cfg):
    out = Path(out)
    root = out / architecture
    root.mkdir(exist_ok=True)
    budget = Budget()
    raw = np.load(out / 'features/raw.npy', mmap_mode='r')
    roles = np.load(out / 'roles.npz')
    y = roles['y']
    torch.set_num_threads(cfg['threads'])
    study = optuna.create_study(study_name=architecture, direction='maximize',
                               storage='sqlite:///' + str((root / 'optuna.db').resolve()).replace('\\', '/'),
                               sampler=optuna.samplers.TPESampler(seed=cfg['seed']), load_if_exists=True)
    if not study.trials and not cfg['smoke']:
        start = dict(width=256, blocks=3, dropout=.15, lr=.0005, weight_decay=.001, pairwise=.05)
        if architecture == 'periodic':
            start.update(frequencies=8, frequency_scale=.1)
        else:
            start['members'] = 4
        study.enqueue_trial(start)
    if not (root / 'chosen.json').exists():
        ti = roles['inner_train']
        if len(ti) > cfg['nn_tune_rows']:
            ti = np.random.default_rng(cfg['seed']).choice(ti, cfg['nn_tune_rows'], replace=False)
        vi = roles['inner_valid']
        qt = QuantileTransformer(n_quantiles=min(1024, len(ti)), output_distribution='normal',
                                 subsample=100000, random_state=cfg['seed'])
        tx, vx = qt.fit_transform(raw[ti]).astype(np.float32), qt.transform(raw[vi]).astype(np.float32)
        pending = root / 'pending_trial.json'
        while len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]) < cfg['nn_trials']:
            budget.check()
            if pending.exists():
                d = json.loads(pending.read_text())
                number, params = d['number'], d['params']
                frozen = study.trials[number]
                if frozen.state == optuna.trial.TrialState.COMPLETE:
                    pending.unlink()
                    continue
            else:
                trial = study.ask()
                number, params = trial.number, sample_params(trial, architecture, cfg['smoke'])
                dump(pending, dict(number=number, params=params))
            model, state = train(tx, y[ti], params, architecture, cfg, root / f'trial_{number:03d}',
                                 cfg['seed'], cfg['nn_epochs'], valid=(vx, y[vi]), budget=budget)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            study.tell(number, state['best_auc'])
            print(f'{architecture}: trial={number} AUC={state["best_auc"]:.7f} epoch={state["best_epoch"]}', flush=True)
            # Predictions/metrics, not optimizer states of completed HPO trials,
            # are needed for resume. Keep output size bounded.
            for name in ['last.pt', 'best.pt']:
                (root / f'trial_{number:03d}' / name).unlink(missing_ok=True)
            pending.unlink()
        best = study.best_trial
        state = json.loads((root / f'trial_{best.number:03d}/metrics.json').read_text())
        dump(root / 'chosen.json', dict(params=best.params, epochs=state['best_epoch'],
                                        inner_auc=best.value, trial=best.number,
                                        selection='inner FIT only; SELECT/AUDIT unseen'))
    chosen = json.loads((root / 'chosen.json').read_text())
    for stage, train_role, apply_roles in [('fit', 'fit', ['select', 'audit']), ('full', 'full', ['test'])]:
        if (root / f'{stage}_predictions.npz').exists():
            continue
        ix = roles[train_role]
        ap = np.concatenate([roles[r] for r in apply_roles])
        oof, fold_predictions, refit_predictions = [], [], []
        for bag in cfg['bags']:
            splitter = StratifiedGroupKFold(cfg['folds'], shuffle=True, random_state=bag)
            bag_oof = np.full(len(ix), np.nan)
            for fold, (a, b) in enumerate(splitter.split(ix, y[ix], roles['groups'][ix])):
                budget.check()
                path = root / f'{stage}_b{bag}_f{fold}.npz'
                if not path.exists():
                    qt = QuantileTransformer(n_quantiles=min(1024, len(a)), output_distribution='normal',
                                             subsample=100000, random_state=bag)
                    tx = qt.fit_transform(raw[ix[a]]).astype(np.float32)
                    model, _ = train(tx, y[ix[a]], chosen['params'], architecture, cfg,
                                     root / f'{stage}_b{bag}_f{fold}', bag * 100 + fold,
                                     chosen['epochs'], budget=budget)
                    device = next(model.parameters()).device
                    atomic_npz(path, valid=predict(model, qt.transform(raw[ix[b]]).astype(np.float32), device),
                               apply=predict(model, qt.transform(raw[ap]).astype(np.float32), device))
                    del model
                    (root / f'{stage}_b{bag}_f{fold}' / 'last.pt').unlink(missing_ok=True)
                z = np.load(path)
                bag_oof[b] = z['valid']
                fold_predictions.append(z['apply'])
            assert np.isfinite(bag_oof).all()
            oof.append(bag_oof)
            path = root / f'{stage}_b{bag}_refit.npz'
            if not path.exists():
                qt = QuantileTransformer(n_quantiles=min(1024, len(ix)), output_distribution='normal',
                                         subsample=100000, random_state=bag)
                model, _ = train(qt.fit_transform(raw[ix]).astype(np.float32), y[ix], chosen['params'],
                                 architecture, cfg, root / f'{stage}_b{bag}_refit', bag * 100,
                                 chosen['epochs'], budget=budget)
                atomic_npz(path, apply=predict(model, qt.transform(raw[ap]).astype(np.float32), next(model.parameters()).device))
                if stage == 'full':
                    save_torch(root / f'model_b{bag}.pt', model.state_dict())
                    joblib.dump(qt, root / f'quantiles_b{bag}.joblib')
                del model
                (root / f'{stage}_b{bag}_refit' / 'last.pt').unlink(missing_ok=True)
            refit_predictions.append(np.load(path)['apply'])
        atomic_npz(root / f'{stage}_predictions.npz', oof=np.mean(oof, axis=0),
                   fold=np.mean(fold_predictions, axis=0), refit=np.mean(refit_predictions, axis=0), ids=ap)
    dump(root / 'status.json', dict(status='COMPLETE', architecture=architecture, no_llm=True))
