"""Ola final de fixes: propagación de fallos y exportación NO silenciosa.

Todo sintético: `main()` se ejecuta con mocks (sin dataset real, GPU, lock ni
checkpoint), `export_results.py` sobre directorios temporales y el reporte se
comprueba sobre el código fuente. Sin experimentos, sin CSV del paper y sin
figuras.
"""

import contextlib
import io
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import analysis
import experiment_config
import export_results
import imputation_experiment_optuna as script
from clases import ImputationExperiment
from experiment_config import CODE_VERSION, RESULT_METRICS, RESULTS_SCHEMA
from experiment_state import Checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = ("mean_mode", "miss_forest", "gain")
SEEDS = [int(s) for s in np.random.default_rng(42).integers(0, 10**9, size=30)]


def write_checkpoint(root, scenario_id, mechanism, rate, n_reps=1):
    cp = Checkpoint(os.path.join(root, scenario_id, "checkpoint_repetitions.jsonl"))
    cp.validate_meta({
        "random_state": 42, "n_repeats": n_reps, "n_trials_optuna": 20,
        "mechanism": mechanism, "missing_rate": rate, "test_size": 0.3,
        "inner_cv_splits": 5, "tune_methods": [],
        "results_schema": RESULTS_SCHEMA, "code_version": CODE_VERSION,
    })
    for rep, seed in enumerate(SEEDS[:n_reps], start=1):
        results = {m: {k: 0.1 for k in RESULT_METRICS} for m in METHODS}
        efficiency = {m: {"runtime_s": 1.0, "energy_kwh": 0.001} for m in METHODS}
        cp.append_rep(rep, seed, results, {}, efficiency=efficiency)
    return cp


class FailurePropagationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_main_propagates_failure_as_exit_1(self):
        """Un escenario que revienta NO devuelve (None, None, None) con exit 0."""
        args = experiment_config.parse_args(["--scenario", "MCAR_20"])
        df = pd.DataFrame(np.random.default_rng(0).normal(size=(60, 4)),
                          columns=["N1", "N2", "F16", "N3_A"])
        with patch("experiment_state.acquire_experiment_lock",
                   return_value=(True, "ok")), \
                patch("experiment_state.install_lock_cleanup"), \
                patch("experiment_state.Checkpoint", MagicMock()), \
                patch("imputation_experiment_optuna.pd.read_csv", return_value=df), \
                patch.object(ImputationExperiment, "run_experiment_repeated_holdout",
                             side_effect=RuntimeError("fallo simulado")), \
                contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                script.main(args)
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("Error en la ejecución: fallo simulado", out.getvalue())
        # La propagación no elimina la degradación explícita de torch (clases.py).
        clases_src = open(os.path.join(ROOT, "clases.py"), encoding="utf-8").read()
        self.assertIn("[DEGRADACIÓN] stack torch no disponible", clases_src)
        self.assertIn("[DEGRADACIÓN] {self.family}: sin torch", clases_src)

    def test_export_fails_on_empty_input_without_writing_csv(self):
        root = os.path.join(self.tmp.name, "vacio")
        os.makedirs(root)
        out = os.path.join(self.tmp.name, "out.csv")
        with self.assertRaisesRegex(ValueError, "0 registros"):
            export_results.export(root, out, require_all=True)
        self.assertFalse(os.path.exists(out))
        self.assertEqual(export_results.main(
            ["--input", root, "--output", out]), 1)
        self.assertFalse(os.path.exists(out))

    def test_export_requires_all_13_scenarios(self):
        """3 escenarios de fixture: sin --allow-partial no se escribe CSV parcial."""
        root = os.path.join(self.tmp.name, "fixture_v2")
        for sid, mec, rate in (("MCAR_20", "MCAR", 0.2), ("MAR_30", "MAR", 0.3),
                               ("MNAR_40", "MNAR", 0.4)):
            write_checkpoint(root, sid, mec, rate)
        df = export_results.export(root, os.path.join(self.tmp.name, "parcial.csv"))
        self.assertEqual(len(export_results.escenarios_faltantes(df)), 10)
        out = os.path.join(self.tmp.name, "real.csv")
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(export_results.main(
                ["--input", root, "--output", out]), 1)
            self.assertEqual(export_results.main(
                ["--input", root, "--output", out, "--allow-partial"]), 0)
        self.assertTrue(os.path.exists(out))  # escrito con --allow-partial
        self.assertEqual(tuple(pd.read_csv(out).columns),
                         export_results.OUTPUT_COLUMNS)
        # Con los 13 escenarios presentes no hay faltantes.
        completo = pd.DataFrame([
            {"mechanism": s["mechanism"], "rate": s["missing_rate"]}
            for s in experiment_config.SCENARIOS_BY_ID.values()
        ])
        self.assertEqual(export_results.escenarios_faltantes(completo), set())

    def test_report_header_documents_diagnostic_mse(self):
        """Ruling: mse = contraste diagnóstico; primarias MAE cont./Error Rate."""
        source = open(os.path.join(ROOT, "clases.py"), encoding="utf-8").read()
        self.assertIn("TESTS ESTADÍSTICOS (muestras pareadas por repetición;",
                      source)
        self.assertIn("métrica de ", source)
        self.assertIn("contraste DIAGNÓSTICA mse", source)
        self.assertIn("Primarias del artículo: MAE sobre continuas y tasa de error",
                      source)
        self.assertEqual(analysis.DEFAULT_METRIC, "mse")  # NO cambiar el default
        doc = open(os.path.join(ROOT, "analysis.py"), encoding="utf-8").read()
        self.assertIn("CONTRASTE DIAGNÓSTICO", doc)
        self.assertIn("PENDIENTE", doc)


if __name__ == "__main__":
    unittest.main()
