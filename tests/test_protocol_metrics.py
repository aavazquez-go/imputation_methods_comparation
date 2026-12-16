"""Protocolo de la revisión 02: escalado, fuga transductiva, métricas y ranking.

Todo es sintético y local: aquí nunca se ejecutan experimentos reales (Task 8).
"""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.impute import SimpleImputer

import missingness
from clases import (
    GAIN, RESULT_METRICS, ImputationExperiment, MissForestWrapper,
    SafeMinMaxScaler,
)


def synthetic_X(n=60, p=6, seed=0):
    return np.random.default_rng(seed).normal(size=(n, p))


def make_experiment():
    exp = ImputationExperiment(random_state=42)
    exp.imputation_methods = {"mean": SimpleImputer(strategy="mean")}
    return exp


class _RecordingImputer:
    """Imputador espía: registra las formas que recibe fit/transform."""

    transductive = True

    def __init__(self, fill=0.0):
        self.fill = fill
        self.fit_shapes = []
        self.transform_shapes = []

    def fit(self, X, y=None):
        self.fit_shapes.append(np.asarray(X).shape)
        return self

    def transform(self, X):
        self.transform_shapes.append(np.asarray(X).shape)
        return np.where(np.isnan(X), self.fill, X)

    def fit_transform(self, X, y=None):
        raise AssertionError("fit_transform sobre el conjunto de evaluación")


class NoLeakageTests(unittest.TestCase):
    def test_no_tuning_after_refit_and_no_test_leakage(self):
        """El modelo ajustado en train se aplica al test sin reajustarlo."""
        X_train = np.array([[1.0, 2.0, np.nan], [3.0, np.nan, 6.0],
                            [7.0, 8.0, 9.0]])
        X_test = np.array([[2.0, np.nan, 3.0], [np.nan, 5.0, 6.0]])

        # 1) Los dos `transform` denunciados por C25/C30/C31 no reentrenan.
        for imputer in (GAIN(epochs=1),
                        MissForestWrapper(n_estimators=3, max_iter=1)):
            with self.subTest(imputer=type(imputer).__name__):
                with patch("clases.TF_AVAILABLE", False), \
                        contextlib.redirect_stdout(io.StringIO()):
                    self.assertIs(imputer.fit(X_train), imputer)
                with patch.object(imputer, "fit_transform",
                                  side_effect=AssertionError("transform reentrenó")):
                    out = imputer.transform(X_test)
                self.assertEqual(out.shape, X_test.shape)
                self.assertFalse(np.isnan(out).any())

        # 2) El holdout final ajusta en train y transforma en test, una vez cada uno;
        #    la búsqueda de hiperparámetros (entrenamiento) nunca recibe el test.
        exp = make_experiment()
        spy = _RecordingImputer()
        y_test = np.where(np.isnan(X_test), 0.0, X_test)
        with patch.object(exp, "tune_with_optuna",
                          side_effect=AssertionError("búsqueda tras el reentrenamiento")):
            result = exp._evaluate_final_holdout(spy, X_train, X_test, y_test)
        self.assertEqual(spy.fit_shapes, [X_train.shape])
        self.assertEqual(spy.transform_shapes, [X_test.shape])
        self.assertEqual(set(result), set(RESULT_METRICS))

        # 3) En el flujo Optuna, tune_with_optuna sólo ve el 70 % de entrenamiento.
        tuned = []

        def fake_tune(self, method_name, X_train_missing, y_train_ground_truth, **kwargs):
            tuned.append((X_train_missing.shape, np.isnan(X_train_missing).any(),
                          np.isnan(y_train_ground_truth).any()))
            return {}, 0.0

        with patch.object(ImputationExperiment, "tune_with_optuna", fake_tune):
            with contextlib.redirect_stdout(io.StringIO()):
                exp.run_experiment_repeated_holdout(
                    synthetic_X(), n_repeats=1, tune_methods=["mean"])
        n_train = int((1 - 0.3) * 60)
        self.assertEqual([t[0][0] for t in tuned], [n_train])
        self.assertTrue(all(not t[2] for t in tuned),
                        "la verdad terreno de la búsqueda no debe estar amputada")


class ScalerOrderTests(unittest.TestCase):
    def test_scaler_fitted_before_amputation(self):
        """El escalador se ajusta con las tuplas COMPLETAS, antes de amputar."""
        events = []
        real_ampute = missingness.ampute

        class ScalerSpy(SafeMinMaxScaler):
            def fit_transform(self, X, y=None):
                events.append(("escalado", bool(np.isnan(np.asarray(X)).any()),
                               np.asarray(X).shape[0]))
                return super().fit_transform(X, y)

        def spy_ampute(X, mechanism, rate, seed, feature_types=None):
            A = np.asarray(X)
            events.append(("amputacion", bool(np.isnan(A).any()), A.shape[0],
                           float(A[~np.isnan(A)].min()), float(A[~np.isnan(A)].max())))
            return real_ampute(X, mechanism, rate, seed, feature_types)

        exp = make_experiment()
        with patch("clases.SafeMinMaxScaler", ScalerSpy), \
                patch("missingness.ampute", side_effect=spy_ampute):
            with contextlib.redirect_stdout(io.StringIO()):
                exp.run_experiment_repeated_holdout(
                    synthetic_X(), n_repeats=1, tune_methods=[], missing_rate=0.3)

        scales = [e for e in events if e[0] == "escalado"]
        amputations = [e for e in events if e[0] == "amputacion"]
        self.assertEqual(len(scales), 1)
        self.assertEqual(len(amputations), 2)
        self.assertEqual(events[0][0], "escalado")
        self.assertFalse(scales[0][1], "el escalador se ajustó después de amputar")
        self.assertEqual(scales[0][2], int((1 - 0.3) * 60))
        for _, has_nan, _, _, _ in amputations:
            self.assertFalse(has_nan, "la amputación debe recibir datos completos")
        # El train escalado está en [0,1] (el escalador se ajustó ahí mismo);
        # en test puede extrapolar fuera de ese rango, sin valores perdidos.
        _, _, _, low, high = amputations[0]
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(high, 1.0)

    def test_train_test_missingness_proportion(self):
        """Misma tasa y mecanismo en train y test; semillas independientes."""
        calls = []
        real_ampute = missingness.ampute

        def spy_ampute(X, mechanism, rate, seed, feature_types=None):
            X_missing, mask = real_ampute(X, mechanism, rate, seed, feature_types)
            calls.append((mask.mean(), rate, mechanism, seed))
            return X_missing, mask

        exp = make_experiment()
        with patch("missingness.ampute", side_effect=spy_ampute):
            with contextlib.redirect_stdout(io.StringIO()):
                exp.run_experiment_repeated_holdout(
                    synthetic_X(), n_repeats=2, tune_methods=[],
                    missing_rate=0.3, mechanism="MNAR")

        self.assertEqual(len(calls), 4)
        for train, test in zip(calls[0::2], calls[1::2]):
            self.assertAlmostEqual(train[0], test[0], delta=0.01)
            self.assertAlmostEqual(train[0], train[1], delta=0.01)
            self.assertEqual((train[1], train[2]), (test[1], test[2]))
            self.assertEqual(train[2], "MNAR")
            self.assertNotEqual(train[3], test[3])


class MetricTests(unittest.TestCase):
    """Métricas por tipo y sólo en las celdas de la máscara."""

    TYPES = missingness.FeatureTypes.from_columns(
        ["N1", "F1", "N3_A", "N3_B", "F2"])

    def setUp(self):
        self.X_full = np.array([
            [0.2, 0.4, 1.0, 0.0, 0.6],
            [0.8, 0.6, 0.0, 1.0, 0.4],
            [0.5, 0.5, 0.0, 1.0, 0.5],
        ])
        self.X_train = self.X_full.copy()
        self.X_train[0, 0] = np.nan
        self.mask = np.zeros(self.X_full.shape, dtype=bool)
        self.mask[0, 0] = True    # continua N1: verdad 0.2
        self.mask[1, 1] = True    # continua F1: verdad 0.6
        self.mask[0, 2] = True    # dummy N3_A: verdad 1.0
        self.mask[1, 3] = True    # dummy N3_B: verdad 1.0
        self.X_test = self.X_full.copy()
        self.X_test[self.mask] = np.nan

        # Lo que devuelve el imputador en las celdas amputadas; las observadas
        # se sustituyen por 777 para detectar cualquier métrica fuera de máscara.
        self.imputations = np.full(self.X_full.shape, 777.0)
        self.imputations[0, 0] = 0.3   # error |0.3-0.2| = 0.1
        self.imputations[1, 1] = 0.8   # error |0.8-0.6| = 0.2
        self.imputations[0, 2] = 0.0   # dummy mal clasificada (verdad 1)
        self.imputations[1, 3] = 1.0   # dummy bien clasificada (verdad 1)
        self.spy = _RecordingImputer()
        self.spy.transform = lambda X: np.where(np.isnan(X), self.imputations, 777.0)

    def evaluate(self, mask=None, feature_types=TYPES):
        X_test = self.X_full.copy()
        X_test[self.mask if mask is None else mask] = np.nan
        exp = make_experiment()
        with contextlib.redirect_stdout(io.StringIO()):
            return exp._evaluate_final_holdout(
                self.spy, self.X_train, X_test, self.X_full,
                feature_types=feature_types)

    def test_metrics_only_on_mask_and_by_type(self):
        res = self.evaluate()
        self.assertEqual(set(res), set(RESULT_METRICS))
        self.assertAlmostEqual(res["mae_continuous"], 0.15)
        self.assertAlmostEqual(res["error_rate_categorical"], 0.5)
        self.assertAlmostEqual(res["mae"], 0.325)
        self.assertAlmostEqual(res["mse"], 0.2625)
        self.assertTrue(np.isfinite(res["r2"]))
        self.assertGreaterEqual(res["fit_time"], 0.0)
        self.assertGreaterEqual(res["impute_time"], 0.0)

        # SME_20 no amputa dummies: Error Rate explícitamente ausente, nunca 0.
        numeric_only = np.zeros(self.X_full.shape, dtype=bool)
        numeric_only[0, 0] = True
        numeric_only[1, 1] = True
        res_no_dummies = self.evaluate(mask=numeric_only)
        self.assertTrue(np.isnan(res_no_dummies["error_rate_categorical"]))
        self.assertNotEqual(res_no_dummies["error_rate_categorical"], 0.0)
        self.assertAlmostEqual(res_no_dummies["mae_continuous"], 0.15)

        # Aviso heredado de la Task 6: con el mecanismo SME_20 real no se
        # amputan dummies (son covariantes), así que Error Rate debe ser NaN.
        rng = np.random.default_rng(3)
        X_sme = rng.normal(size=(40, self.X_full.shape[1]))
        X_sme[:, 2:4] = (X_sme[:, 2:4] > 0).astype(float)
        X_tr_sme, _ = missingness.ampute(X_sme, "SME", 0.2, 11, self.TYPES)
        X_te_sme, _ = missingness.ampute(X_sme, "SME", 0.2, 12, self.TYPES)
        exp = make_experiment()
        with contextlib.redirect_stdout(io.StringIO()):
            res_sme = exp._evaluate_final_holdout(
                SimpleImputer(strategy="mean"), X_tr_sme, X_te_sme, X_sme,
                feature_types=self.TYPES)
        self.assertTrue(np.isnan(res_sme["error_rate_categorical"]))
        self.assertTrue(np.isfinite(res_sme["mae_continuous"]))

    def test_no_mse_only_ranking(self):
        # Tres métodos con órdenes distintos por métrica.
        by_repeat = {
            "a": [{"mse": 0.1, "r2": 0.1, "mae_continuous": 0.5,
                   "error_rate_categorical": 0.1},
                  {"mse": 0.2, "r2": 0.2, "mae_continuous": 0.6,
                   "error_rate_categorical": 0.2}],
            "b": [{"mse": 0.3, "r2": 0.9, "mae_continuous": 0.1,
                   "error_rate_categorical": 0.6},
                  {"mse": 0.4, "r2": 0.8, "mae_continuous": 0.2,
                   "error_rate_categorical": 0.7}],
            "c": [{"mse": 0.5, "r2": 0.5, "mae_continuous": 0.3,
                   "error_rate_categorical": np.nan},
                  {"mse": 0.6, "r2": 0.6, "mae_continuous": 0.4,
                   "error_rate_categorical": np.nan}],
        }
        # El esquema completo se rellena donde falte (reanudación/checkpoint).
        by_repeat = {m: [dict.fromkeys(RESULT_METRICS, np.nan) | r for r in vals]
                     for m, vals in by_repeat.items()}
        exp = make_experiment()
        agg = exp.aggregate_results(by_repeat)
        for method, a in agg.items():
            for metric in RESULT_METRICS:
                for stat in ("median", "q1", "q3", "mean", "std"):
                    self.assertIn(f"{stat}_{metric}", a, (method, metric, stat))
        self.assertAlmostEqual(agg["a"]["median_mse"], 0.15)
        self.assertAlmostEqual(agg["a"]["q1_mse"], 0.125)
        self.assertAlmostEqual(agg["a"]["q3_mse"], 0.175)
        self.assertAlmostEqual(agg["a"]["mean_mse"], 0.15)
        # Métrica sin celdas: agregado NaN explícito, no un 0 silencioso.
        self.assertTrue(np.isnan(agg["c"]["median_error_rate_categorical"]))

        ranks = exp.rank_per_metric(agg)
        self.assertEqual(set(ranks), set(RESULT_METRICS))
        self.assertEqual(ranks["mse"], ["a", "b", "c"])
        self.assertEqual(ranks["mae_continuous"], ["b", "c", "a"])
        self.assertEqual(ranks["r2"], ["b", "c", "a"])  # mayor es mejor
        self.assertEqual(ranks["error_rate_categorical"], ["a", "b"])
        self.assertGreater(len(set(tuple(v) for v in ranks.values())), 1)

        exp.repeated_results = {"by_repeat": by_repeat, "n_repeats": 2,
                                "aggregates": agg}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            report = exp.generate_repeated_holdout_report()
        # Sin ordenación por mediana del MSE ni ranking único: orden de catálogo.
        self.assertEqual(list(report["Método"]), ["a", "b", "c"])
        for metric in RESULT_METRICS:
            self.assertIn(f"{metric} Mediana (test)", report.columns)
            self.assertIn(f"{metric} Media (test)", report.columns)
        self.assertNotIn("Ordenado por MSE", buf.getvalue())
        self.assertIn("por métrica", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
