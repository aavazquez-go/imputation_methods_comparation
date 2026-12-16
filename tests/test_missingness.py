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

# Cabecera real de datasets/df_encoded.csv (solo la línea de cabecera, no el
# dataset): 33 numéricas (7 N<n> + 26 ratios F<n>) y 24 dummies N<n>_<etiqueta>.
REAL_COLUMNS = (
    "N1,N2,N6,N7,N12,N13,N14,F16,F17,F18,F19,F20,F21,F22,F23,F24,F25,F27,"
    "F28,F29,F30,F31,F33,F34,F35,F36,F37,F38,F39,F40,F41,F42,F43,"
    "N3_Agriculture,N3_Construction,N3_Industry,N3_Services,N4_Cooperative,"
    "N4_Limited Company,N4_Other legal form,N4_Public Limited Company,"
    "N5_No,N5_Yes,N8_Medium enterprise,N8_Microenterprise,N8_Small company,"
    "N9_No,N9_Yes,N10_Denied,N10_Does not exist or is not audited,"
    "N10_Favorable,N10_Qualified,N10_Unfavorable,N11_Female,N11_Male,"
    "N15_No,N15_Yes"
).split(",")
REAL_TYPES = FeatureTypes.from_columns(REAL_COLUMNS)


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


class RealHeaderMissingnessTests(unittest.TestCase):
    """Cobertura sobre la forma de la cabecera real (57 columnas, n impar)."""

    def real_X(self, n=201):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(n, len(REAL_COLUMNS)))
        for j in REAL_TYPES.dummy_indices:
            X[:, j] = (rng.random(n) < 0.25 + 0.01 * (j % 5)).astype(float)
        return X

    @staticmethod
    def risk(X, cause, types):
        """Riesgo [5]: valores bajos (continua) o frecuencia de categoría."""
        if types.kinds[cause] == "numeric":
            return X[:, cause]
        vals, counts = np.unique(X[:, cause], return_counts=True)
        freq = dict(zip(vals, counts))
        return np.array([freq[v] for v in X[:, cause]], dtype=float)

    def test_real_header_feature_types(self):
        self.assertEqual(len(REAL_COLUMNS), 57)
        self.assertEqual(REAL_TYPES.names, tuple(REAL_COLUMNS))
        self.assertEqual(len(REAL_TYPES.numeric_indices), 33)
        self.assertEqual(len(REAL_TYPES.dummy_indices), 24)
        self.assertEqual(sum(REAL_TYPES.is_ratio(j) for j in range(57)), 26)
        for name in ("N3_Agriculture", "N4_Cooperative", "N8_Medium enterprise",
                     "N10_Denied", "N11_Female", "N15_No"):
            self.assertEqual(REAL_TYPES.kinds[REAL_COLUMNS.index(name)], "dummy")
        # SME intercala covariantes N* (tamaño/antigüedad) y dummies
        cov = missingness.sme_covariate_indices(REAL_TYPES, 0.2, 200, 57)
        self.assertTrue(any(j in REAL_TYPES.numeric_indices for j in cov))
        self.assertTrue(any(j in REAL_TYPES.dummy_indices for j in cov))
        self.assertFalse(any(REAL_TYPES.is_ratio(j) for j in cov))
        # Los 4 mecanismos funcionan con la cabecera real y tasa exacta
        X = self.real_X()
        for mechanism in MECHANISMS:
            with self.subTest(mechanism=mechanism):
                X_missing, mask = ampute(X, mechanism, 0.2, 3, REAL_TYPES)
                self.assertEqual(int(mask.sum()), round(0.2 * X.size))
                self.assertEqual(int(np.isnan(X_missing).sum()), int(mask.sum()))
                if mechanism != "SME":  # SME amputa sobre todo ratios F*
                    self.assertTrue(mask[:, REAL_TYPES.dummy_indices].any())

    def test_mar_dummy_causative_uses_frequency(self):
        """La rama por frecuencia de [5] se ejercita con las dummies reales."""
        X = self.real_X()
        for seed in range(20):
            _, mask = ampute(X, "MAR", 0.3, seed, REAL_TYPES)
            cause = int(np.flatnonzero(~mask.any(axis=0))[0])
            if cause in REAL_TYPES.dummy_indices:
                risk = self.risk(X, cause, REAL_TYPES)
                rows = mask.any(axis=1)
                self.assertLess(risk[rows].mean(), risk[~rows].mean())
                break
        else:
            self.fail("ninguna semilla eligió una dummy real como causante")

    def test_mar_50_keeps_causative_dependence(self):
        """MAR_50 no degenera en MCAR: la causante sigue gobernando el riesgo."""
        for p, types, X in ((57, REAL_TYPES, self.real_X()),
                            (6, TYPES, synthetic_X())):
            for rate in (0.4, 0.5):
                for seed in (1, 2, 3):
                    with self.subTest(p=p, rate=rate, seed=seed):
                        _, mask = ampute(X, "MAR", rate, seed, types)
                        self.assertEqual(int(mask.sum()), round(rate * X.size))
                        cause = int(np.flatnonzero(~mask.any(axis=0))[0])
                        risk = self.risk(X, cause, types)
                        rows = mask.any(axis=1)
                        self.assertLess(risk[rows].mean(), risk[~rows].mean())

    def test_mnar_50_odd_rows_exact_rate(self):
        """n impar y rate 0.5: capacidad suficiente para la tasa exacta."""
        X = self.real_X(201)
        k = round(0.5 * X.size)
        for seed in range(20):
            with self.subTest(seed=seed):
                X_missing, mask = ampute(X, "MNAR", 0.5, seed, REAL_TYPES)
                self.assertEqual(int(mask.sum()), k)
                self.assertEqual(int(np.isnan(X_missing).sum()), k)
                for j in REAL_TYPES.numeric_indices[:5]:
                    median = np.median(X[:, j])
                    hidden = X[mask[:, j], j]
                    self.assertTrue(np.all(hidden <= median) or np.all(hidden >= median))
