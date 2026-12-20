"""Mini-lotes de ``TorchModelImputer`` (fit/transform) con stack simulado.

Sin torch, GPU ni dataset real: se emula lo justo de torch (tensores sobre
numpy, ``where``/``rand_like``/``zeros_like``, optimizador y ``no_grad``) para
ejecutar el ``fit``/``transform`` reales y comprobar que ``_forward`` recibe
sólo lotes ``<= torch_batch_size`` (la máscara del transformer se genera por
lote) y que ``transform`` reconstruye todas las filas.
"""

import contextlib
import io
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from sklearn.impute import SimpleImputer

import clases
from clases import (
    OLA_CONFIG, DEEP_IMPUTERS, ImputationExperiment, TorchModelImputer,
    TransformerImputer, _release_torch_cuda_cache, _deep_imputer,
    torch_row_batches, torch_training_batches,
)


class _FakeTensor:
    """Tensor mínimo sobre numpy para ejecutar el bucle real de entrenamiento."""

    def __init__(self, data, device='cpu', dtype=None):
        self.data = np.asarray(data, dtype=dtype)
        self.device = device

    @property
    def shape(self):
        return self.data.shape

    def _other(self, other):
        return other.data if isinstance(other, _FakeTensor) else other

    def __sub__(self, other):
        return _FakeTensor(self.data - self._other(other), self.device)

    def __rsub__(self, other):
        return _FakeTensor(self._other(other) - self.data, self.device)

    def __mul__(self, other):
        return _FakeTensor(self.data * self._other(other), self.device)

    def __rmul__(self, other):
        return _FakeTensor(self._other(other) * self.data, self.device)

    def __pow__(self, power):
        return _FakeTensor(self.data ** power, self.device)

    def __truediv__(self, other):
        return _FakeTensor(self.data / self._other(other), self.device)

    def __lt__(self, other):
        return _FakeTensor(self.data < self._other(other), self.device,
                           dtype=bool)

    def __and__(self, other):
        return _FakeTensor(np.logical_and(self.data, self._other(other)),
                           self.device, dtype=bool)

    def __getitem__(self, key):
        return _FakeTensor(self.data[key], self.device)

    def sum(self, axis=None):
        return _FakeTensor(self.data.sum(axis=axis), self.device)

    def clamp(self, min=0):
        return _FakeTensor(np.maximum(self.data, min), self.device)

    def bool(self):
        return _FakeTensor(self.data.astype(bool), self.device, dtype=bool)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.data

    def backward(self):
        pass

    def __float__(self):
        return float(self.data)


class _FakeModel:
    def __init__(self):
        self.training = False
        self.to_calls = []

    def to(self, device):
        self.to_calls.append(device)
        self.device = device
        return self

    def parameters(self):
        return [object()]

    def train(self):
        self.training = True
        return self

    def eval(self):
        self.training = False
        return self


class _FakeOptimizer:
    def __init__(self, params, lr=None, weight_decay=None):
        self.params = list(params)

    def zero_grad(self):
        pass

    def step(self):
        pass


def fake_torch_stack(cuda_available=False):
    def tensor(data, device=None):
        return _FakeTensor(np.asarray(data), device or 'cpu')

    def rand_like(x):
        # 1.0 => (1.0 < 0.1) es False: denoising determinista en el test.
        return _FakeTensor(np.ones_like(x.data), x.device)

    def zeros_like(x):
        return _FakeTensor(np.zeros_like(x.data), x.device)

    def where(condition, x, y):
        return _FakeTensor(np.where(condition.data, x.data, y.data),
                           getattr(y, 'device', 'cpu'))

    torch = types.SimpleNamespace(
        tensor=tensor,
        rand_like=rand_like,
        zeros_like=zeros_like,
        where=where,
        manual_seed=lambda seed: None,
        optim=types.SimpleNamespace(AdamW=_FakeOptimizer),
        no_grad=lambda: contextlib.nullcontext(),
        cuda=types.SimpleNamespace(
            is_available=lambda: cuda_available,
            empty_cache=lambda: None),
    )
    return {'torch': torch, 'pl': None, 'tabnet': None}


class _RecordingImputer(TorchModelImputer):
    """Subclase sin arquitectura real: registra cada lote que recibe ``_forward``."""

    family = 'recording'

    def __init__(self, **kwargs):
        kwargs.setdefault('device', 'cpu')
        kwargs.setdefault('epochs', 1)
        kwargs.setdefault('early_stopping', 10)
        super().__init__(**kwargs)
        self.forward_observed = []
        self.forward_rows = []

    def _build_model(self, stack, n_features):
        return _FakeModel()

    def _forward(self, model, x, observed):
        observed = np.asarray(observed, dtype=bool)
        self.forward_observed.append(observed.copy())
        self.forward_rows.append(observed.shape[0])
        # Reconstrucción: repite la columna 0 en todas las columnas. En
        # transform la columna 0 lleva el id de fila, así se verifica que cada
        # fila se reconstruyó en su posición.
        col0 = np.asarray(x.data, dtype=float)[:, :1]
        data = np.repeat(col0, observed.shape[1], axis=1)
        return _FakeTensor(data, x.device), {}


class TorchBatchHelpersTests(unittest.TestCase):
    def test_row_batches_for_transform(self):
        self.assertEqual(torch_row_batches(7, 3),
                         [(0, 3), (3, 6), (6, 7)])
        self.assertEqual(torch_row_batches(0, 3), [])
        self.assertEqual(torch_row_batches(3, 0),
                         [(0, 1), (1, 2), (2, 3)])

    def test_training_batches_cover_all_rows_without_single_row_batch(self):
        for n_rows, batch_size in ((9, 4), (10, 4), (5, 4), (513, 512),
                                   (402, 200), (8, 3)):
            with self.subTest(n_rows=n_rows, batch_size=batch_size):
                batches = torch_training_batches(
                    n_rows, batch_size, np.random.default_rng(0))
                sizes = [len(batch) for batch in batches]
                flat = np.concatenate(batches)
                self.assertEqual(len(flat), n_rows)
                self.assertEqual(sorted(flat.tolist()), list(range(n_rows)))
                self.assertTrue(all(size <= batch_size for size in sizes), sizes)
                self.assertTrue(all(size >= 2 for size in sizes), sizes)
        # Partición reproducible con la misma semilla y permutada.
        first = torch_training_batches(20, 6, np.random.default_rng(7))
        second = torch_training_batches(20, 6, np.random.default_rng(7))
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(np.concatenate(first), np.arange(20)))


class TorchBatchingTests(unittest.TestCase):
    @patch('clases.import_torch_stack', return_value=fake_torch_stack())
    def test_fit_and_transform_use_batches_and_reconstruct_all_rows(self, _stack):
        n_rows, batch_size, p = 9, 3, 3
        imputer = _RecordingImputer(torch_batch_size=batch_size, epochs=2,
                                    early_stopping=10, seed=3)
        X_train = np.column_stack([
            np.arange(n_rows, dtype=float),
            np.arange(n_rows, dtype=float) + 100.0,
            np.arange(n_rows, dtype=float) + 200.0,
        ])
        X_train[1, 2] = np.nan  # columna 2 con ausencia
        self.assertIs(imputer.fit(X_train), imputer)
        # 2 épocas x 3 lotes (9 filas -> 3+3+3); nunca un lote > batch_size.
        self.assertEqual(imputer.forward_rows, [3, 3, 3] * 2)
        self.assertTrue(all(rows <= batch_size for rows in imputer.forward_rows))
        self.assertTrue(all(obs.shape[1] == p for obs in imputer.forward_observed))
        epoch_observed = [
            sum(obs.sum() for obs in imputer.forward_observed[start:start + 3])
            for start in (0, 3)
        ]
        self.assertEqual(epoch_observed,
                         [int(np.sum(~np.isnan(X_train)))] * 2)

        # transform: 8 filas con huecos en varias filas; lotes 3,3,2.
        X_test = np.column_stack([
            np.arange(8, dtype=float),
            np.arange(8, dtype=float) + 100.0,
            np.arange(8, dtype=float) + 200.0,
        ])
        X_test[0, 1] = np.nan
        X_test[4, 2] = np.nan
        X_test[7, 2] = np.nan
        imputer.forward_rows.clear()
        imputer.forward_observed.clear()
        out = imputer.transform(X_test)
        self.assertEqual(imputer.forward_rows, [3, 3, 2])
        self.assertTrue(all(rows <= batch_size for rows in imputer.forward_rows))
        self.assertEqual(out.shape, X_test.shape)
        # Todas las filas se reconstruyeron: las celdas ausentes reciben el id
        # de su fila (la reconstrucción de prueba repite la columna 0).
        np.testing.assert_allclose(out[0, 1], 0.0)
        np.testing.assert_allclose(out[4, 2], 4.0)
        np.testing.assert_allclose(out[7, 2], 7.0)
        # Las celdas observadas se preservan intactas.
        observed = ~np.isnan(X_test)
        np.testing.assert_allclose(out[observed], X_test[observed])

    @patch('clases.import_torch_stack', return_value=fake_torch_stack())
    def test_transform_with_batch_of_one_is_valid(self, _stack):
        """En inferencia sí se permite un lote final de 1 fila (BatchNorm eval)."""
        imputer = _RecordingImputer(torch_batch_size=2, epochs=1)
        X_train = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])
        imputer.fit(X_train)
        imputer.forward_rows.clear()
        X_test = np.array([[0.0, np.nan], [1.0, np.nan], [2.0, np.nan]])
        out = imputer.transform(X_test)
        self.assertEqual(imputer.forward_rows, [2, 1])
        np.testing.assert_allclose(out[:, 1], [0.0, 1.0, 2.0])

    @patch('clases.import_torch_stack', return_value=fake_torch_stack())
    def test_transformer_inherits_batching_and_generates_batch_mask(self, _stack):
        """TransformerImputer recibe observed por lote (no el conjunto completo)."""
        n_rows, batch_size, p = 7, 3, 2
        imputer = TransformerImputer(torch_batch_size=batch_size, epochs=1,
                                     device='cpu')
        seen = []

        def spy_forward(model, x, observed):
            seen.append(np.asarray(observed).shape)
            # La máscara se construye con el observed del lote, no con 7 filas.
            nhead = clases.transformer_nhead(
                clases.transformer_d_model(observed.shape[1], imputer.nhead),
                imputer.nhead)
            mask = clases.transformer_attention_mask(observed, nhead)
            self.assertEqual(mask.shape,
                             (observed.shape[0] * nhead, p, p))
            return _FakeTensor(np.asarray(x.data, dtype=float), x.device), {}

        imputer._build_model = lambda stack, n_features: _FakeModel()
        imputer._forward = spy_forward
        X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, np.nan],
                      [4.0, 1.0], [5.0, 0.0], [6.0, 1.0]])
        imputer.fit(X)
        # 7 filas con bs=3 => lotes 3 y 4? ceil(7/3)=3 -> 3,2,2 (todos <= 3).
        self.assertTrue(all(rows[0] <= batch_size for rows in seen))
        self.assertEqual(sum(rows[0] for rows in seen), n_rows)
        self.assertTrue(all(rows[0] >= 2 for rows in seen))
        seen.clear()
        out = imputer.transform(X)
        self.assertTrue(all(rows[0] <= batch_size for rows in seen))
        self.assertEqual(sum(rows[0] for rows in seen), n_rows)
        self.assertEqual(out.shape, X.shape)
        self.assertFalse(np.isnan(out).any())

    def test_torch_batch_size_wired_in_config_and_deep_imputer(self):
        self.assertEqual(OLA_CONFIG['torch_batch_size'], 512)
        self.assertEqual(_deep_imputer(TransformerImputer, {}, 7).torch_batch_size,
                         512)
        custom = _deep_imputer(TransformerImputer,
                               {'torch_batch_size': 128}, 7)
        self.assertEqual(custom.torch_batch_size, 128)
        exp = ImputationExperiment()
        built = exp._build_imputer_with_params(
            'transformer', {'torch_batch_size': 64})
        self.assertEqual(built.torch_batch_size, 64)
        self.assertEqual(exp._build_imputer_with_params(
            'transformer', {}).torch_batch_size, 512)
        # Los 3 métodos deep comparten el parámetro, sin chocar con GAIN.
        for name in DEEP_IMPUTERS:
            self.assertEqual(exp._build_imputer_with_params(
                name, {'torch_batch_size': 32}).torch_batch_size, 32)


class CudaCacheCleanupTests(unittest.TestCase):
    def test_release_torch_cuda_cache_calls_empty_cache_only_with_cuda(self):
        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
            is_available=lambda: True,
            empty_cache=MagicMock()))
        with patch.dict(sys.modules, {'torch': fake_torch}):
            self.assertTrue(_release_torch_cuda_cache())
        fake_torch.cuda.empty_cache.assert_called_once()

        fake_torch.cuda.empty_cache.reset_mock()
        fake_torch.cuda.is_available = lambda: False
        with patch.dict(sys.modules, {'torch': fake_torch}):
            self.assertFalse(_release_torch_cuda_cache())
        fake_torch.cuda.empty_cache.assert_not_called()

    def test_release_torch_cuda_cache_is_inert_without_torch(self):
        with patch.dict(sys.modules, {'torch': None}):
            self.assertFalse(_release_torch_cuda_cache())

    def test_experiment_loop_releases_cache_after_each_method(self):
        exp = ImputationExperiment(random_state=42)
        exp.imputation_methods = {'mean': SimpleImputer(strategy='mean')}
        X = np.random.default_rng(0).normal(size=(60, 4))
        with patch('clases._release_torch_cuda_cache') as release, \
                contextlib.redirect_stdout(io.StringIO()):
            exp.run_experiment_repeated_holdout(
                X, n_repeats=1, tune_methods=[], checkpoint=None)
        self.assertEqual(release.call_count, 1)


if __name__ == '__main__':
    unittest.main()
