"""Catálogo de 15 métodos y comprobación sintética de imputación."""

import contextlib
import io
import unittest
import warnings

import numpy as np

from clases import (
    EXPECTED_METHODS, METHOD_REGISTRY, TRANSDUCTIVE_METHODS,
    ImputationExperiment, is_transductive,
)

# Parámetros reducidos para que el smoke sea rápido aquí (sin GPU ni librerías
# pesadas); la matriz real usa OLA_CONFIG/DEFAULT_PARAMS en la máquina destino.
FAST_PARAMS = {
    'max_iter': 1,
    'mlp_max_iter': 20,
    'n_estimators': 5,
    'epochs': 1,
    'max_iters': 2,
    'hidden_layer_sizes': (16,),
    'batch_size': 64,
    'early_stopping': 1,
}


class MethodRegistryTests(unittest.TestCase):
    def test_registry_complete(self):
        exp = ImputationExperiment()
        self.assertEqual(set(exp.imputation_methods), set(EXPECTED_METHODS))
        self.assertEqual(len(exp.imputation_methods), 15)
        self.assertEqual(set(METHOD_REGISTRY), set(EXPECTED_METHODS))
        # El catálogo y la marca de las instancias deben concordar (Task 8).
        for name, imputer in exp.imputation_methods.items():
            self.assertEqual(is_transductive(name),
                             is_transductive(imputer=imputer))
        self.assertEqual(TRANSDUCTIVE_METHODS, frozenset(
            name for name in EXPECTED_METHODS if is_transductive(name)))

    def test_fit_impute_smoke(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(200, 6))
        missing_mask = rng.random(X.shape) < 0.2
        X_missing = X.copy()
        X_missing[missing_mask] = np.nan
        exp = ImputationExperiment()

        for name in EXPECTED_METHODS:
            with self.subTest(method=name):
                imputer = exp._build_imputer_with_params(name, FAST_PARAMS)
                # Los adaptadores imprimen su progreso y sklearn avisa de no
                # convergencia con iteraciones tan cortas: silenciar el smoke.
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter('ignore')
                    imputed = imputer.fit_transform(X_missing)
                self.assertEqual(imputed.shape, X_missing.shape)
                self.assertFalse(np.isnan(imputed).any(), f'{name} deja NaN')
                np.testing.assert_allclose(
                    imputed[~missing_mask], X_missing[~missing_mask],
                    err_msg=f'{name} altera celdas observadas')
