"""Regresión del fallo ``Weights sum to zero, can't be normalized`` en bagging_mlp.

Causa (sklearn 1.9.1): ``BaggingRegressor`` detecta que ``MLPRegressor.fit``
acepta ``sample_weight`` y hace el bootstrap pasando pesos de frecuencia
(``np.bincount``: ~37 % de filas con peso 0) en vez de reindexar X/y. El último
mini-lote de ``MLPRegressor`` (``n_samples % 200`` filas) puede caer entero en
filas de peso 0 y ``np.average(..., weights=sample_weight)`` lanza
``ZeroDivisionError``. El envoltorio ``SampleWeightFreeMLPRegressor`` oculta
``sample_weight`` de la firma de ``fit`` y fuerza el bootstrap por indexado.
"""

import contextlib
import io
import os
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import BaggingRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.neural_network import MLPRegressor
from sklearn.utils.validation import has_fit_parameter

from clases import (
    ImputationExperiment, SampleWeightFreeMLPRegressor,
)
from experiment_config import CODE_VERSION, RESULTS_SCHEMA
from experiment_state import Checkpoint

FAST = {'n_estimators': 3, 'mlp_max_iter': 15, 'max_iter': 1}
META = {
    'random_state': 42, 'n_repeats': 1, 'n_trials_optuna': 2,
    'mechanism': 'MCAR', 'missing_rate': 0.2, 'test_size': 0.3,
    'inner_cv_splits': 5, 'tune_methods': [],
    'results_schema': RESULTS_SCHEMA, 'code_version': CODE_VERSION,
}


class BaggingMLPTests(unittest.TestCase):
    def test_zero_sum_sample_weight_batch_reproduces_failure(self):
        """Causa raíz: un lote final (2 filas) con sample_weight todo cero."""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(202, 4))
        y = rng.normal(size=202)
        sample_weight = np.ones(202)
        sample_weight[-2:] = 0.0
        mlp = MLPRegressor(hidden_layer_sizes=(8,), max_iter=1, shuffle=False,
                           random_state=0)
        with self.assertRaisesRegex(ZeroDivisionError, 'Weights sum to zero'):
            mlp.fit(X, y, sample_weight=sample_weight)

    def test_bagging_mlp_uses_sample_weight_free_base_estimator(self):
        exp = ImputationExperiment(random_state=42)
        imputer = exp._build_imputer_with_params('bagging_mlp', FAST)
        self.assertIsInstance(imputer, IterativeImputer)
        self.assertIsInstance(imputer.estimator, BaggingRegressor)
        self.assertIsInstance(imputer.estimator.estimator,
                              SampleWeightFreeMLPRegressor)
        self.assertFalse(has_fit_parameter(
            imputer.estimator.estimator, 'sample_weight'))

    def test_bagging_mlp_fit_transform_does_not_hit_zero_weights(self):
        """Datos y semilla que hacían fallar al MLP con sample_weight."""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 4))
        mask = rng.random(X.shape) < 0.2
        X_missing = X.copy()
        X_missing[mask] = np.nan
        exp = ImputationExperiment(random_state=42)
        imputer = exp._build_imputer_with_params('bagging_mlp', FAST)
        with warnings.catch_warnings(), \
                contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter('ignore')
            out = imputer.fit_transform(X_missing)
        self.assertEqual(out.shape, X_missing.shape)
        self.assertFalse(np.isnan(out).any())
        np.testing.assert_allclose(out[~mask], X_missing[~mask])

    def test_bagging_mlp_does_not_tumble_repetition(self):
        """Una repetición con bagging_mlp se completa y se checkpointea."""
        with tempfile.TemporaryDirectory() as tmp:
            cp = Checkpoint(os.path.join(tmp, 'cp.jsonl'))
            cp.validate_meta(META)
            exp = ImputationExperiment(random_state=42)
            exp.imputation_methods = {
                'bagging_mlp': exp._build_imputer_with_params('bagging_mlp', FAST)
            }
            original = exp._build_imputer_with_params
            X = np.random.default_rng(0).normal(size=(60, 4))
            with patch.object(
                    exp, '_build_imputer_with_params',
                    side_effect=lambda mname, params: original(mname, FAST)), \
                    warnings.catch_warnings(), \
                    contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter('ignore')
                results = exp.run_experiment_repeated_holdout(
                    X, n_repeats=1, tune_methods=[], checkpoint=cp, resume=True)
            self.assertTrue(np.isfinite(
                results['by_repeat']['bagging_mlp'][0]['mse']))
            record = cp.load().reps[1]
            self.assertNotIn('failed_methods', record)
            self.assertTrue(np.isfinite(record['results']['bagging_mlp']['mse']))


if __name__ == '__main__':
    unittest.main()
