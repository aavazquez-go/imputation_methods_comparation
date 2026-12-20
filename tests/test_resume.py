import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.impute import SimpleImputer

from clases import ImputationExperiment
from experiment_config import CODE_VERSION, RESULT_METRICS, RESULTS_SCHEMA
from experiment_state import Checkpoint


def make_experiment():
    exp = ImputationExperiment(n_folds=5, random_state=42)
    exp.imputation_methods = {"mean": SimpleImputer(strategy="mean")}
    return exp


def tiny_X():
    return np.random.default_rng(0).normal(size=(60, 4))


META = {
    "random_state": 42, "n_repeats": 3, "n_trials_optuna": 2,
    "mechanism": "MCAR", "missing_rate": 0.2, "test_size": 0.3,
    "inner_cv_splits": 5, "tune_methods": [],
    "results_schema": RESULTS_SCHEMA, "code_version": CODE_VERSION,
}


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "cp.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def run_three(self, cp_path, resume=True):
        cp = Checkpoint(cp_path)
        cp.validate_meta(META)
        exp = make_experiment()
        exp.run_experiment_repeated_holdout(
            tiny_X(), n_repeats=3, tune_methods=[], checkpoint=cp, resume=resume
        )
        return exp

    def read_records(self):
        with open(self.path) as f:
            lines = [json.loads(line) for line in f if line.strip()]
        return lines

    def test_uninterrupted_run_writes_one_checkpoint_per_rep(self):
        self.run_three(self.path)
        recs = self.read_records()
        reps = [r["rep"] for r in recs if "rep" in r]
        self.assertEqual(reps, [1, 2, 3])
        expected = list(np.random.default_rng(42).integers(0, 10**9, size=3))
        self.assertEqual([r["rep_seed"] for r in recs if "rep" in r], expected)
        # Esquema de resultados de la Task 8 en cada repetición del checkpoint.
        self.assertEqual(set(recs[1]["results"]["mean"]), set(RESULT_METRICS))

    def test_resume_skips_completed_reps_and_preserves_seed(self):
        first = self.run_three(self.path)
        before = self.read_records()
        first_two_mse = [before[1]["results"]["mean"]["mse"],
                         before[2]["results"]["mean"]["mse"]]
        # Dejar solo las dos primeras repeticiones como completadas
        # (la línea 0 es la metadata; las líneas 1 y 2 son las reps 1 y 2)
        with open(self.path, "w") as f:
            for line in before[:3]:
                f.write(json.dumps(line) + "\n")

        second = self.run_three(self.path)
        after = self.read_records()
        self.assertEqual([r["rep"] for r in after[1:]], [1, 2, 3])
        self.assertEqual(after[-1]["rep_seed"], before[3]["rep_seed"])
        vals = second.repeated_results["by_repeat"]["mean"]
        self.assertEqual(len(vals), 3)
        self.assertEqual([v["mse"] for v in vals[:2]], first_two_mse)
        self.assertEqual(set(vals[0]), set(RESULT_METRICS))

    def test_resume_false_ignores_checkpoint(self):
        self.run_three(self.path, resume=False)
        recs = [r for r in self.read_records() if "rep" in r]
        self.assertEqual([r["rep"] for r in recs], [1, 2, 3])

    def test_resume_with_gap_keeps_results_in_repetition_order(self):
        first_records = self.read_records_from_fresh_run()
        # Conservar meta + reps 1 y 3; la rep 2 queda pendiente
        with open(self.path, "w") as f:
            for line in [first_records[0], first_records[1], first_records[3]]:
                f.write(json.dumps(line) + "\n")
        second = self.run_three(self.path)
        vals = second.repeated_results["by_repeat"]["mean"]
        self.assertEqual(
            [v["mse"] for v in vals],
            [first_records[1]["results"]["mean"]["mse"],
             first_records[2]["results"]["mean"]["mse"],
             first_records[3]["results"]["mean"]["mse"]],
        )

    def test_resume_false_resets_checkpoint(self):
        cp = Checkpoint(self.path)
        cp.validate_meta(META)
        for rep in range(1, 6):
            cp.append_rep(rep, rep * 100, {"mean": {"mse": float(rep)}}, {})
        self.run_three(self.path, resume=False)
        recs = [r for r in self.read_records() if "rep" in r]
        self.assertEqual([r["rep"] for r in recs], [1, 2, 3])

    def read_records_from_fresh_run(self):
        with open(self.path, "w") as f:
            pass
        self.run_three(self.path)
        return self.read_records()


    def test_failed_repetition_is_not_checkpointed(self):
        """Nuevo contrato: un fallo DE MÉTODO no descarta la repetición.

        La repetición se checkpointea con NaN/null en el método fallido y
        ``failed_methods``; al reanudar NO se re-ejecuta. Un fallo fatal fuera
        del bucle de métodos (abajo) sí sigue sin checkpointearse.
        """
        cp = Checkpoint(self.path)
        cp.validate_meta(META)
        exp = make_experiment()
        original = exp._build_imputer_with_params
        calls = {"n": 0}

        def flaky(mname, params):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("fallo transitorio")
            return original(mname, params)

        with patch.object(exp, "_build_imputer_with_params", side_effect=flaky), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            exp.run_experiment_repeated_holdout(
                tiny_X(), n_repeats=2, tune_methods=[], checkpoint=cp, resume=True
            )
        self.assertIn("[AVISO] repetición 1 con métodos fallidos: mean",
                      out.getvalue())
        recs = [r for r in self.read_records() if "rep" in r]
        self.assertEqual([r["rep"] for r in recs], [1, 2])
        self.assertEqual(recs[0]["failed_methods"], ["mean"])
        self.assertTrue(all(v is None for v in recs[0]["results"]["mean"].values()))
        self.assertNotIn("failed_methods", recs[1])
        self.assertTrue(np.isfinite(recs[1]["results"]["mean"]["mse"]))

        # Reanudar no re-ejecuta ni la rep 1 (fallida) ni la rep 2.
        exp2 = make_experiment()
        with patch.object(exp2, "_build_imputer_with_params",
                          side_effect=AssertionError("no debe re-ejecutarse")), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            resumed = exp2.run_experiment_repeated_holdout(
                tiny_X(), n_repeats=2, tune_methods=[], checkpoint=cp, resume=True)
        self.assertIn("[AVISO] repetición 1 ya completada con métodos fallidos: mean",
                      out.getvalue())
        vals = resumed["by_repeat"]["mean"]
        self.assertEqual(len(vals), 2)
        self.assertTrue(all(v is None for v in vals[0].values()))
        self.assertTrue(np.isfinite(vals[1]["mse"]))

    def test_fatal_repetition_failure_is_not_checkpointed(self):
        """Una excepción fuera del bucle de métodos no escribe la repetición."""
        import missingness
        cp = Checkpoint(self.path)
        cp.validate_meta(META)
        exp = make_experiment()
        original = missingness.ampute
        calls = {"n": 0}

        def fatal_first(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("fallo fatal de la repetición")
            return original(*args, **kwargs)

        with patch("missingness.ampute", side_effect=fatal_first), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "fallo fatal"):
                exp.run_experiment_repeated_holdout(
                    tiny_X(), n_repeats=2, tune_methods=[], checkpoint=cp,
                    resume=True)
        self.assertEqual([r for r in self.read_records() if "rep" in r], [])
        # Al reanudar, la repetición 1 pendiente se rehace y se comprueba.
        resumed = self.run_three(self.path)
        recs = [r for r in self.read_records() if "rep" in r]
        self.assertEqual([r["rep"] for r in recs], [1, 2, 3])
        self.assertEqual(len(resumed.repeated_results["by_repeat"]["mean"]), 3)


class PlotGuardTests(unittest.TestCase):
    def test_plot_history_without_studies_returns_none(self):
        exp = make_experiment()
        exp.studies = {}
        self.assertIsNone(exp.plot_optuna_history("gain", repeat_idx=-1))
        self.assertIsNone(exp.plot_optuna_param_importances("gain", repeat_idx=-1))
