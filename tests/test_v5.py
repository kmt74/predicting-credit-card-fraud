"""Meaningful CPU checks: leakage boundaries, exact resume and no LLM imports."""
import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from s6e11_v5.common import Paused, config
from s6e11_v5.data import labels, prepare
from s6e11_v5.features import make_features, smooth_encode
from s6e11_v5.neural import TabularNet, predict, seed_all, train


class StopAfter:
    def __init__(self, n):
        self.n = n

    def check(self):
        self.n -= 1
        if self.n < 0:
            raise Paused('intentional test interruption')


class V5Tests(unittest.TestCase):
    def test_exact_anchor_column_and_sample_id_alignment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data = root/'data'; base = root/'base'; out = root/'out'
            data.mkdir(); base.mkdir()
            columns = ['amount_usd'] + [f'f{i}' for i in range(23)]
            f = pd.DataFrame(np.arange(110*24).reshape(110, 24), columns=columns)
            tr = f.iloc[:100].copy(); tr.insert(0, 'id', np.arange(100)); tr['is_fraud'] = np.arange(100) % 2
            te = f.iloc[100:].copy(); te.insert(0, 'id', np.arange(100, 110))
            tr.to_csv(data/'train.csv', index=False); te.to_csv(data/'test.csv', index=False)
            pd.DataFrame({'id': np.arange(109, 99, -1), 'is_fraud': .5}).to_csv(data/'sample_submission.csv', index=False)
            for role, ix, filename in [('fit', np.arange(60), 'oof_fit_v4.csv'),
                    ('select', np.arange(60, 80), 'select_predictions.csv'),
                    ('audit', np.arange(80, 100), 'audit_predictions.csv')]:
                d = tr.iloc[ix][['id', 'is_fraud']].copy()
                d['a0.5|logistic_rank'] = .2 + .1*d.is_fraud
                d['a1.0|logistic_rank'] = .7
                d.to_csv(base/filename, index=False)
            pd.DataFrame({'id': np.arange(100, 110), 'is_fraud': np.arange(10)/20+.1}).to_csv(base/'submission_logistic_rank.csv', index=False)
            frame, roles, yy = prepare(data, data, out, config(False), base)
            with np.load(out/'anchors.npz') as z:
                np.testing.assert_allclose(z['select'], .2 + .1*yy[roles['select']])
                np.testing.assert_allclose(z['test'], (np.arange(10)/20+.1)[::-1])
            with np.load(out/'roles.npz') as z:
                np.testing.assert_array_equal(z['test_ids'], np.arange(109, 99, -1))

    def test_no_language_model_dependency(self):
        forbidden = {'transformers', 'tokenizers', 'openai', 'anthropic', 'litellm', 'vllm',
                     'huggingface_hub', 'sentence_transformers', 'tabpfn', 'requests', 'urllib'}
        for p in (ROOT / 'src/s6e11_v5').glob('*.py'):
            tree = ast.parse(p.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse({a.name.split('.')[0] for a in node.names} & forbidden, str(p))
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn((node.module or '').split('.')[0], forbidden, str(p))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, ['from_pretrained', 'load_state_dict_from_url'])

    def test_labels_and_unknown_key_prior(self):
        self.assertEqual(labels(pd.Series(['0', '1.0', 'False', 'true'])).tolist(), [0, 1, 0, 1])
        encoded = smooth_encode(['a', 'a', 'b', 'b'], np.array([0, 1, 0, 0]), ['unknown'])
        self.assertAlmostEqual(encoded[0, 0], np.log(.25/.75))
        self.assertEqual(encoded[0, 1], 0.)

    def test_holdout_labels_cannot_enter_fit_features(self):
        rng = np.random.default_rng(12)
        f = pd.DataFrame({'amount_usd': np.arange(100) / 7,
                          'channel': np.tile(['Online', 'POS'], 50), 'used_vpn': np.tile(['False', 'True'], 50)})
        roles = dict(inner_train=np.arange(40), inner_valid=np.arange(40, 60), fit=np.arange(60),
                     select=np.arange(60, 75), audit=np.arange(75, 90), full=np.arange(90), test=np.arange(90, 100))
        y = rng.integers(0, 2, len(f))
        changed = y.copy(); changed[60:90] = 1 - changed[60:90]
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp)/'a', Path(temp)/'b'
            a.mkdir(); b.mkdir()
            make_features(f, roles, y, a, config(True))
            make_features(f, roles, changed, b, config(True))
            for name in ['inner_train', 'inner_inner_valid', 'fit_train', 'fit_select', 'fit_audit']:
                np.testing.assert_array_equal(np.load(a/'features'/f'{name}.npz')['tree'],
                                              np.load(b/'features'/f'{name}.npz')['tree'])
            # Group-crossfitted row encodings exclude that row's own label.
            own_changed = y.copy(); own_changed[0] = 1-y[0]
            c = Path(temp)/'c'; c.mkdir()
            make_features(f, roles, own_changed, c, config(True))
            np.testing.assert_array_equal(np.load(a/'features/fit_train.npz')['tree'][0],
                                          np.load(c/'features/fit_train.npz')['tree'][0])

    def test_periodic_full_training_and_exact_mid_epoch_resume(self):
        cfg = dict(config(True), nn_epochs=3, nn_batch=32, nn_min_epochs=1, checkpoint_steps=2)
        params = dict(width=32, blocks=2, dropout=.2, lr=.001, weight_decay=.01,
                      pairwise=.05, frequencies=4, frequency_scale=.1)
        x = np.random.default_rng(5).normal(size=(192, 8)).astype(np.float32)
        y = (x[:, 0] + x[:, 1] > 1).astype(np.int64)
        seed_all(17)
        before = TabularNet(8, params, 'periodic').frequencies.detach().clone()
        with tempfile.TemporaryDirectory() as temp:
            whole, _ = train(x, y, params, 'periodic', cfg, Path(temp)/'whole', 17, 3)
            with self.assertRaises(Paused):
                train(x, y, params, 'periodic', cfg, Path(temp)/'resume', 17, 3, budget=StopAfter(2))
            resumed, _ = train(x, y, params, 'periodic', cfg, Path(temp)/'resume', 17, 3)
            self.assertFalse(torch.equal(before, whole.frequencies.detach().cpu()))
            self.assertTrue(all(p.requires_grad for p in whole.parameters()))
            for name, value in whole.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.state_dict()[name]), name)
            np.testing.assert_array_equal(predict(whole, x, torch.device('cpu')),
                                          predict(resumed, x, torch.device('cpu')))

    def test_fast_ensemble_members_receive_gradients(self):
        p = dict(width=32, blocks=2, dropout=.1, members=4)
        model = TabularNet(8, p, 'resnet')
        score = model(torch.randn(20, 8))
        self.assertEqual(tuple(score.shape), (20, 4))
        score.square().mean().backward()
        for name, weight in model.named_parameters():
            self.assertIsNotNone(weight.grad, name)
            self.assertTrue(torch.isfinite(weight.grad).all(), name)


if __name__ == '__main__':
    unittest.main(verbosity=2)
