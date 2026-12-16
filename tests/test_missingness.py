"""Tests de generación de ausencias (Task 6), sobre datos sintéticos 200x6."""

import unittest

import numpy as np
import pandas as pd

import experiment_config
import imputation_experiment_optuna as script
import missingness
from missingness import FeatureTypes, ampute

N, P = 200, 6
COLUMNS = ("N1", "N2", "F1", "F2", "sector_A", "reporting")
TYPES = FeatureTypes.from_columns(COLUMNS)
RATES = (0.2, 0.3, 0.4, 0.5)
MECHANISMS = ("MCAR", "MAR", "MNAR", "SME")


def synthetic_X():
    """200x6: 4 numéricas (2 covariantes N*, 2 ratios F*) + 2 dummies."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(N, P))
    X[:, 4] = (rng.random(N) < 0.4).astype(float)
    X[:, 5] = (rng.random(N) < 0.25).astype(float)
    return X


class MissingnessTests(unittest.TestCase):
    def test_exact_rate(self):
        X = synthetic_X()
        for mechanism in MECHANISMS:
            for rate in RATES:
                with self.subTest(mechanism=mechanism, rate=rate):
                    X_missing, mask = ampute(X, mechanism, rate, 7, TYPES)
                    k = round(rate * X.size)
                    self.assertEqual(mask.shape, X.shape)
                    self.assertEqual(mask.dtype, np.bool_)
                    self.assertEqual(int(mask.sum()), k)
                    self.assertEqual(int(np.isnan(X_missing).sum()), k)
                    np.testing.assert_array_equal(X_missing[~mask], X[~mask])
                    self.assertFalse(np.isnan(X).any())  # X no se modifica

        # Nombres/tipos de columna conservados (Task 8: MAE por tipo, Error Rate)
        self.assertEqual(TYPES.names, COLUMNS)
        self.assertEqual(TYPES.kinds, ("numeric",) * 4 + ("dummy",) * 2)
        self.assertEqual(TYPES.numeric_indices, (0, 1, 2, 3))
        self.assertEqual(TYPES.dummy_indices, (4, 5))
        df = pd.DataFrame(X, columns=COLUMNS)
        df_missing, mask_df = ampute(df, "MCAR", 0.2, 7, TYPES)
        self.assertEqual(list(df_missing.columns), list(COLUMNS))
        np.testing.assert_array_equal(mask_df, ampute(X, "MCAR", 0.2, 7, TYPES)[1])
        self.assertEqual(int(np.isnan(df_missing.to_numpy()).sum()),
                         int(mask_df.sum()))

    def test_mar_causative_variable(self):
        X = synthetic_X()
        causatives = set()
        for seed in range(8):
            _, mask = ampute(X, "MAR", 0.3, seed, TYPES)
            # [5]: una variable causante elegida al azar no recibe ausencias
            untouched = np.flatnonzero(~mask.any(axis=0))
            self.assertEqual(len(untouched), 1)
            cause = int(untouched[0])
            causatives.add(cause)
            # tasa repartida entre las p-1 variables restantes
            per_column = mask.sum(axis=0)[mask.any(axis=0)]
            self.assertLessEqual(int(per_column.max() - per_column.min()), 1)
            # categorías por frecuencia (dummy) o valores bajos (continua)
            if TYPES.kinds[cause] == "numeric":
                risk = X[:, cause]
            else:
                vals, counts = np.unique(X[:, cause], return_counts=True)
                freq = dict(zip(vals, counts))
                risk = np.array([freq[v] for v in X[:, cause]], dtype=float)
            rows_missing = mask.any(axis=1)
            self.assertLess(risk[rows_missing].mean(), risk[~rows_missing].mean())
        self.assertGreater(len(causatives), 1)  # la elección depende de la semilla

    def test_mnar_rejects_rate_above_50(self):
        X = synthetic_X()
        for rate in (0.51, 0.6):
            with self.subTest(rate=rate):
                with self.assertRaisesRegex(ValueError, "50"):
                    ampute(X, "MNAR", rate, 1, TYPES)
        # [20]: división en dos mitades por la mediana, una mitad amputada
        _, mask = ampute(X, "MNAR", 0.5, 1, TYPES)
        self.assertEqual(int(mask.sum()), 600)
        for j in TYPES.numeric_indices:
            median = np.median(X[:, j])
            hidden = X[mask[:, j], j]
            self.assertTrue(np.all(hidden <= median) or np.all(hidden >= median))

    def test_seed_reproducibility(self):
        X = synthetic_X()
        before = np.random.get_state()
        for mechanism in MECHANISMS:
            with self.subTest(mechanism=mechanism):
                X_a, mask_a = ampute(X, mechanism, 0.3, 99, TYPES)
                X_b, mask_b = ampute(X, mechanism, 0.3, 99, TYPES)
                np.testing.assert_array_equal(mask_a, mask_b)
                np.testing.assert_array_equal(X_a, X_b)
                _, mask_c = ampute(X, mechanism, 0.3, 100, TYPES)
                self.assertFalse(np.array_equal(mask_a, mask_c))
        # nada de np.random.seed global: el estado global queda intacto
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_non_monotone_pattern(self):
        X = synthetic_X()
        for mechanism in MECHANISMS:
            with self.subTest(mechanism=mechanism):
                _, mask = ampute(X, mechanism, 0.2, 3, TYPES)
                self.assertGreater(int(mask.any(axis=0).sum()), 1)
                self.assertGreater(int(mask.any(axis=1).sum()), 1)
                self.assertFalse(mask.all(axis=1).any())
                # patrón no monótono: dos columnas con ausencias no anidadas
                scattered = any(
                    (mask[:, a] & ~mask[:, b]).any()
                    and (mask[:, b] & ~mask[:, a]).any()
                    for a in range(P) for b in range(P)
                )
                self.assertTrue(scattered)

    def test_sme_mechanism_uses_sme_covariates(self):
        X = synthetic_X()
        rate = 0.2
        cov = list(missingness.sme_covariate_indices(TYPES, rate, N, P))
        self.assertTrue(cov)
        self.assertIn(TYPES.names.index("N1"), cov)  # tamaño/antigüedad
        self.assertIn(TYPES.names.index("sector_A"), cov)  # sector/solvencia/reporte
        _, mask = ampute(X, "SME", rate, 11, TYPES)
        self.assertFalse(mask[:, cov].any())  # covariantes siempre observadas
        ratios = [i for i, name in enumerate(TYPES.names) if name.startswith("F")]
        self.assertTrue(all(mask[:, j].any() for j in ratios))  # ratios F*: objetivo

        # sin usar el valor que se va a ocultar: alterar las columnas objetivo
        # no cambia la máscara (sólo cuentan las covariantes y la semilla)
        targets = [j for j in range(P) if j not in cov]
        X_alt = X.copy()
        X_alt[:, targets] = np.random.default_rng(123).normal(size=(N, len(targets)))
        _, mask_alt = ampute(X_alt, "SME", rate, 11, TYPES)
        np.testing.assert_array_equal(mask, mask_alt)

        # ausencia informativa: tamaño/antigüedad bajos ⇒ más celdas ocultas
        size_col = TYPES.names.index("N1")
        small = X[:, size_col] <= np.median(X[:, size_col])
        self.assertGreater(int(mask[small].sum()), int(mask[~small].sum()))

        # la regla queda expuesta en el meta del escenario SME
        meta = script.build_meta(experiment_config.get_scenario("SME_20"), 5)
        self.assertEqual(meta["mechanism"], "SME")
        self.assertEqual(meta["sme_rule"], missingness.SME_RULE)
        self.assertIn("calibration", meta["sme_rule"])
        self.assertNotIn(
            "sme_rule",
            script.build_meta(experiment_config.get_scenario("MCAR_20"), 5),
        )
