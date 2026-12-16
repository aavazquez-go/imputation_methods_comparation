"""Tests del diagnóstico de la repetición atípica 3 (Task 11), todo sintético.

No se lee el dataset real, no hay GPU/lock/experimentos y no se escribe ningún
informe real: checkpoints de fixture en ``TemporaryDirectory`` y datos 200x6.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import diagnose_partition3 as diag
import experiment_config
import export_results
import imputation_experiment_optuna as script
from clases import SafeMinMaxScaler
from experiment_config import CODE_VERSION, RESULT_METRICS, RESULTS_SCHEMA
from experiment_state import Checkpoint

SEEDS = diag.rep_seeds(5)
SCENARIO = experiment_config.get_scenario("MCAR_20")
METHODS = ("mean_mode", "miss_forest")


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def fixture_checkpoint(root, scenario_id="MCAR_20", n_reps=5):
    """Checkpoint REAL de ``Checkpoint`` con el esquema ``revision02-v3``."""
    path = os.path.join(root, scenario_id, "checkpoint_repetitions.jsonl")
    cp = Checkpoint(path)
    cp.validate_meta(script.build_meta(
        experiment_config.SCENARIOS_BY_ID[scenario_id], n_reps, []))
    for rep, seed in enumerate(SEEDS[:n_reps], start=1):
        results = {}
        for j, method in enumerate(METHODS):
            results[method] = {key: 0.1 * (j + 1) + 0.01 * rep
                               for key in RESULT_METRICS}
            results[method]["mse"] *= 10 if rep == diag.ATYPICAL_REP else 1
            if rep == 2 or (rep == diag.ATYPICAL_REP and method == METHODS[0]):
                results[method]["error_rate_categorical"] = np.nan
        cp.append_rep(rep, seed, results, {},
                      efficiency={m: {"runtime_s": 1.0, "energy_kwh": 0.001}
                                  for m in METHODS})
    return path


class ReproducibilityTests(unittest.TestCase):
    def test_atypical_seed_is_rep3_of_default_rng(self):
        seeds = diag.rep_seeds(30)
        self.assertEqual(len(seeds), 30)
        self.assertEqual(seeds[diag.ATYPICAL_REP - 1], 654571518)
        self.assertEqual(tuple(seeds[:5]), diag.BASELINE_SEEDS)

    def test_rep_seeds_rejects_generator_that_no_longer_matches(self):
        with patch("diagnose_partition3.np.random.default_rng",
                   return_value=np.random.default_rng(7)):
            with self.assertRaisesRegex(ValueError, "repetición 3"):
                diag.rep_seeds(30)

    def test_partition_matches_the_production_shuffle(self):
        X = np.arange(200 * 6, dtype=float).reshape(200, 6)
        tr, te = diag.partition(X, diag.ATYPICAL_SEED)
        rng = np.random.default_rng(diag.ATYPICAL_SEED)
        idx = np.arange(200)
        rng.shuffle(idx)
        self.assertEqual((tr.shape, te.shape), ((140, 6), (60, 6)))
        np.testing.assert_array_equal(tr, X[idx[:140]])
        np.testing.assert_array_equal(te, X[idx[140:]])
        other, _ = diag.partition(X, diag.BASELINE_SEEDS[0])
        self.assertFalse(np.array_equal(tr, other))

    def test_reproduce_uses_safe_scaler_before_ampute(self):
        X, types = diag.synthetic_data()
        st = diag.reproduce(X, types, SCENARIO, diag.ATYPICAL_SEED)
        # Comportamiento real de clases.py: escalado ANTES de amputar, con
        # SafeMinMaxScaler sobre las tuplas completas de train.
        X_tr_full, X_te_full = diag.partition(X, diag.ATYPICAL_SEED)
        scaler = SafeMinMaxScaler()
        X_tr = scaler.fit_transform(X_tr_full)
        X_te = scaler.transform(X_te_full)
        _, mask_te = diag.missingness.ampute(
            X_te, SCENARIO["mechanism"], SCENARIO["missing_rate"],
            diag.ATYPICAL_SEED + 12345, types)
        np.testing.assert_allclose(st.test_rate_by_col, mask_te.mean(axis=0))
        self.assertEqual(st.amputed_cells, round(0.2 * 60 * 6))
        self.assertAlmostEqual(st.test_rate_by_col.mean(), 0.2)
        self.assertEqual(st.n_train, 140)
        self.assertEqual(st.n_test, 60)

    def test_degenerate_range_has_no_extrapolation_but_other_columns_may(self):
        """C43: SafeMinMaxScaler elimina la extrapolación en columnas constantes."""
        X, types = diag.synthetic_data()
        st = diag.reproduce(X, types, SCENARIO, diag.ATYPICAL_SEED)
        self.assertEqual(st.degenerate, ("N3_B",))
        self.assertEqual(st.degenerate_outside, 0)
        self.assertGreater(st.test_outside, 0)  # MinMaxScaler NO recorta
        self.assertGreaterEqual(st.test_max_excursion, 0)
        self.assertTrue(np.isfinite(st.amputed_std))

    def test_diagnose_and_top_columns_identify_rep3(self):
        X, types = diag.synthetic_data()
        stats = diag.diagnose(X, types, SCENARIO, 5)
        self.assertEqual(len(stats), 5)
        self.assertEqual([st.rep for st in stats], [1, 2, 3, 4, 5])
        self.assertEqual(stats[2].seed, diag.ATYPICAL_SEED)
        cols = diag.top_columns(stats, types.names)
        self.assertEqual(len(cols), 5)
        for name, rate, median, diff, z in cols:
            self.assertIn(name, types.names)
            self.assertAlmostEqual(diff, rate - median)
            self.assertTrue(np.isnan(z) or np.isfinite(z))


class MethodRowsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_method_rows_volcado_real_por_metodo(self):
        path = fixture_checkpoint(self.tmp.name)
        _meta, reps = export_results.read_checkpoint(path)
        rows = diag.method_rows("fixture", reps)
        text = "\n".join(rows)
        self.assertIn("| método | métrica | rep 3 | mediana otras reps | cociente |",
                      rows)
        self.assertIn("| `mean_mode` | `mse` |", text)
        self.assertIn("| `miss_forest` | `mse` |", text)
        # La rep 3 del fixture tiene un MSE 10 veces mayor en ambos métodos.
        for row in rows:
            if row.startswith("| `"):
                method, metric, value, median, ratio = [
                    cell.strip() for cell in row.strip("|").split("|")]
                if metric == "`mse`":
                    self.assertAlmostEqual(float(value) / float(median), 10,
                                           places=4)
                    self.assertAlmostEqual(float(ratio), 10, places=4)
        # NaN/null de una métrica no medida se muestra como «—», nunca como 0.
        self.assertIn("| `mean_mode` | `error_rate_categorical` | — |", text)

    def test_method_rows_without_rep3_is_pending(self):
        path = fixture_checkpoint(self.tmp.name, n_reps=2)
        _meta, reps = export_results.read_checkpoint(path)
        rows = diag.method_rows("fixture", reps)
        self.assertIn("PENDIENTE", "\n".join(rows))
        self.assertIn("654571518", "\n".join(rows))


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def findings(self, args, sources=()):
        X, types = diag.synthetic_data()
        stats = diag.diagnose(X, types, SCENARIO, 5)
        return diag.render_findings(args, stats, types, sources, smoke=True)

    def test_update_report_preserves_decision_and_is_idempotent(self):
        path = os.path.join(self.tmp.name, "analisis_particion_atipica.md")
        before = ("# Informe\n\n" + diag.BEGIN_MARK + "\nPENDIENTE\n"
                  + diag.END_MARK + "\n\n## Decisión C46\nforzar que no ocurra "
                  "o 30 repeticiones; con la revisora.\n")
        with open(path, "w", encoding="utf-8") as f:
            f.write(before)
        args = diag.parse_args(["--smoke", "--report", path])
        findings = self.findings(args)
        diag.update_report(path, findings)
        out = read_text(path)
        self.assertEqual(out.count(diag.BEGIN_MARK), 1)
        self.assertEqual(out.count(diag.END_MARK), 1)
        self.assertIn("### D3. Extrapolación", out)
        self.assertIn("654571518", out)
        self.assertIn("SafeMinMaxScaler", out)
        self.assertIn("## Decisión C46", out)
        self.assertIn("forzar que no ocurra", out)
        self.assertNotIn("PENDIENTE\n" + diag.END_MARK, out)
        diag.update_report(path, findings)
        self.assertEqual(read_text(path), out)

    def test_update_report_requires_both_markers(self):
        path = os.path.join(self.tmp.name, "sin_marcadores.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("texto intacto\n")
        args = diag.parse_args(["--smoke", "--report", path])
        with self.assertRaisesRegex(ValueError, "marcadores"):
            diag.update_report(path, self.findings(args))
        self.assertEqual(read_text(path), "texto intacto\n")

    def test_render_findings_is_deterministic_and_marks_pending_fields(self):
        args = diag.parse_args(["--smoke"])
        first = self.findings(args)
        self.assertEqual(first, self.findings(args))
        self.assertIn("C43", first)
        self.assertIn("C46", first)
        self.assertIn("PENDIENTE", first)
        self.assertIn("sin checkpoints", first)


class CliTests(unittest.TestCase):
    def test_defaults_and_report_path(self):
        args = diag.parse_args([])
        self.assertEqual(args.scenario, "MCAR_20")
        self.assertEqual(args.n_repeats, experiment_config.N_REPEATS)
        self.assertFalse(args.smoke)
        self.assertTrue(args.report.endswith(
            os.path.join("docs", "analisis_particion_atipica.md")))
        other = diag.parse_args(["--paper", "/tmp/paper", "--report", "/tmp/r.md",
                                 "--scenario", "MAR_30", "--n-repeats", "5"])
        self.assertEqual(other.report, "/tmp/r.md")
        self.assertEqual(other.scenario, "MAR_30")
        self.assertEqual(other.n_repeats, 5)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                diag.parse_args(["--n-repeats", "2"])

    def test_smoke_does_not_read_dataset_results_or_report(self):
        with patch("pandas.read_csv",
                   side_effect=AssertionError("no debe leer el dataset")), \
             patch.object(diag, "read_sources",
                          side_effect=AssertionError("no debe leer resultados")), \
             patch.object(diag, "update_report",
                          side_effect=AssertionError("no debe escribir el informe")):
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(diag.main(["--smoke"]), 0)
        out = buf.getvalue()
        self.assertIn("[SMOKE] OK", out)
        self.assertIn("seed=654571518", out)

    def test_read_sources_only_reads_available_checkpoints(self):
        """En destino: línea base + corrida nueva; sin corrida ⇒ aviso, no fallo."""
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "results_v2")
            fixture_checkpoint(root)
            baseline = fixture_checkpoint(os.path.join(tmp, "baseline"),
                                         scenario_id="MCAR_20", n_reps=5)
            args = diag.parse_args(["--paper", tmp, "--baseline", baseline,
                                    "--input", root])
            with contextlib.redirect_stdout(io.StringIO()):
                sources = diag.read_sources(args)
            self.assertEqual(len(sources), 2)
            self.assertIn("Línea base", sources[0][0])
            self.assertIn(RESULTS_SCHEMA, sources[1][0])
            self.assertEqual(len(sources[0][1]), 5)
            self.assertEqual(sources[0][1][2]["rep_seed"], diag.ATYPICAL_SEED)
            # Sin la corrida nueva, el diagnóstico sigue siendo ejecutable.
            args.input = os.path.join(tmp, "vacio")
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                sources = diag.read_sources(args)
            self.assertEqual(len(sources), 1)
            self.assertIn("[AVISO]", buf.getvalue())
            self.assertIn("PENDIENTES", buf.getvalue())

    def test_read_sources_rejects_foreign_schema(self):
        """Un checkpoint de otro esquema no se cuela en el informe (Task 10)."""
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture_checkpoint(tmp)
            meta, reps = export_results.read_checkpoint(path)
            meta["results_schema"] = "revision02-v2"
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(meta) + "\n")
                for rep in reps:
                    f.write(json.dumps(rep) + "\n")
            args = diag.parse_args(["--paper", tmp, "--input", tmp,
                                    "--baseline", os.path.join(tmp, "no.md")])
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "otro esquema"):
                    diag.read_sources(args)
