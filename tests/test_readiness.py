"""Readiness de la Task 10: código LISTO para la máquina destino, sin experimentos.

Todo sintético: checkpoints de fixture, datos 60x4 y exportaciones a
``TemporaryDirectory``. No se lee el dataset real, no hay GPU/lock ni se
escribe ``results_v2/`` ni ``docs/imputation_results_v2.csv``.
"""

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

import analysis
import clases
import experiment_config
import experiment_state
import export_results
import imputation_experiment_optuna as script
from clases import ImputationExperiment
from experiment_config import CODE_VERSION, RESULT_METRICS, RESULTS_SCHEMA
from experiment_state import Checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = ("mean_mode", "miss_forest", "gain")
SEEDS = [int(s) for s in np.random.default_rng(42).integers(0, 10**9, size=30)]


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def write_checkpoint(root, scenario_id, mechanism, rate, n_reps=2,
                     methods=METHODS, error_rate_nan=False):
    """Fixture de un escenario con el escritor REAL de ``Checkpoint``."""
    cp = Checkpoint(os.path.join(root, scenario_id, "checkpoint_repetitions.jsonl"))
    cp.validate_meta({
        "random_state": 42, "n_repeats": n_reps, "n_trials_optuna": 20,
        "mechanism": mechanism, "missing_rate": rate, "test_size": 0.3,
        "inner_cv_splits": 5, "tune_methods": [],
        "results_schema": RESULTS_SCHEMA, "code_version": CODE_VERSION,
    })
    for rep, seed in enumerate(SEEDS[:n_reps], start=1):
        results, efficiency = {}, {}
        for j, method in enumerate(methods):
            results[method] = {key: 0.1 * (j + 1) + 0.01 * rep
                               for key in RESULT_METRICS}
            if error_rate_nan:
                results[method]["error_rate_categorical"] = np.nan
            efficiency[method] = {"runtime_s": 0.5 + 0.1 * j,
                                  "energy_kwh": 0.0001 * (j + 1)}
        cp.append_rep(rep, seed, results, {}, efficiency=efficiency)
    return cp


def fixture_root(tmp, sme=False):
    """Fixture sintético: 3 escenarios (o SME_20) con checkpoints completos."""
    root = os.path.join(tmp, "fixture_v2")
    for scenario_id, mechanism, rate in (("MCAR_20", "MCAR", 0.2),
                                         ("MAR_30", "MAR", 0.3),
                                         ("MNAR_40", "MNAR", 0.4)):
        if not sme:
            write_checkpoint(root, scenario_id, mechanism, rate)
    if sme:
        write_checkpoint(root, "SME_20", "SME", 0.2, error_rate_nan=True)
    return root


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_readiness(self):
        """SCENARIOS, CLI, exportador, guía, presupuesto y dependencias congruentes."""
        cfg = experiment_config
        self.assertEqual(len(cfg.SCENARIOS), 13)
        self.assertEqual(len(cfg.SCENARIOS_BY_ID), 13)
        self.assertEqual(cfg.SCENARIOS_BY_ID["SME_20"]["mechanism"], "SME")
        self.assertEqual({s["id"] for s in cfg.SCENARIOS},
                         {f"{m}_{int(r*100)}" for m in cfg.MECHANISMS
                          for r in cfg.MISSING_RATES} | {"SME_20"})
        # 30 repeticiones por CLI (main.tex / C46), con --pilot y --n-repeats N.
        self.assertEqual(cfg.N_REPEATS, 30)
        args = cfg.parse_args([])
        self.assertEqual(args.n_repeats, 30)
        self.assertEqual(cfg.parse_args(["--pilot"]).n_repeats, cfg.PILOT_N_REPEATS)
        self.assertEqual(cfg.parse_args(["--n-repeats", "7"]).n_repeats, 7)
        for flag, attr in (("--resume", "resume"), ("--dry-run", "dry_run"),
                           ("--smoke", "smoke")):
            self.assertTrue(getattr(cfg.parse_args([flag]), attr))
        self.assertEqual(cfg.parse_args(["--scenario", "SME_20"]).scenario, "SME_20")
        # Exportador y guía existen y son congruentes con la CLI.
        parsed = export_results.parse_args(
            ["--input", self.tmp.name, "--output", os.path.join(self.tmp.name, "out.csv")])
        self.assertEqual(parsed.input, self.tmp.name)
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "export_results.py")))
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "verify_baseline.py")))
        guide = read_text(os.path.join(ROOT, "GUIA_EJECUCION_REVISION02.md"))
        required = (
            "review-02-benchmark", "Python 3.13", "python3.13 -m venv .venv",
            "pip install -r requeriments.txt", "datasets/df_encoded.csv",
            "sha256sum", "CUDA 12.5", "kaleido", "verify_baseline.py",
            "unittest discover", "--dry-run", "--smoke", "test_gpu.py",
            "MCAR_20", "SME_20", "--resume", "--n-repeats", "tmux", "nohup",
            "experiment.log", "results_v2/<id>/checkpoint_repetitions.jsonl",
            "export_results.py", "images/metodologia.pdf", "validate_meta",
            ".experiment.lock", "codecarbon", "NVML", "*.pdf", "revision02-v3",
            "/tmp/opencode/piloto_MCAR_20_5reps", "difieren: n_repeats",
            "SCENARIOS_BY_ID", "reps=10",
            "diagnose_partition3.py --smoke", "docs/analisis_particion_atipica.md",
            "654571518", "forzar que no ocurra",
        )
        for token in required:
            self.assertIn(token, guide, f"falta {token!r} en la guía")
        budget = read_text(os.path.join(ROOT, "docs",
                                        "presupuesto_computacional.md"))
        for token in ("39 h", "72×", "30", "50 000", "8 h/rep", "10",
                      "OLA_CONFIG", "S = 0,29/h", "150·h", "> 1200 h"):
            self.assertIn(token, budget, f"falta {token!r} en el presupuesto")
        requirements = read_text(os.path.join(ROOT, "requeriments.txt"))
        for token in ("kaleido==1.5.0", "codecarbon", "scipy", "torch"):
            self.assertIn(token, requirements)
        # Guías antiguas marcadas como históricas, apuntando a la vigente.
        for rel in ("GUIA_EJECUCION_OTRA_PC.md",
                    os.path.join("docs", "EJECUCION_OTRA_MAQUINA.md")):
            text = read_text(os.path.join(ROOT, rel))
            self.assertIn("HISTÓRICA", text)
            self.assertIn("GUIA_EJECUCION_REVISION02.md", text)

    def test_result_schema(self):
        """Esquema del CSV, results_schema vigente y prefijo de semillas."""
        self.assertEqual(RESULTS_SCHEMA, "revision02-v3")
        self.assertEqual(export_results.OUTPUT_COLUMNS, (
            "mechanism", "rate", "method", "repetition", "mae", "error_rate",
            "mse", "runtime_s", "energy_kwh", "seed",
        ))
        root = fixture_root(self.tmp.name)
        out = os.path.join(self.tmp.name, "imputation_results_v2.csv")
        df = export_results.export(root, out)
        self.assertEqual(tuple(pd.read_csv(out).columns),
                         export_results.OUTPUT_COLUMNS)
        self.assertEqual(sorted(df.mechanism.unique()), ["MAR", "MCAR", "MNAR"])
        self.assertEqual(set(df.method), set(METHODS))
        self.assertEqual(set(df.rate), {0.2, 0.3, 0.4})
        self.assertEqual(sorted(df.seed.unique()), sorted(SEEDS[:2]))
        # default_rng(42): las 5 semillas de la línea base son el prefijo de 30.
        self.assertEqual(SEEDS[:5], [89250953, 773956048, 654571518,
                                     438878439, 433015235])
        self.assertEqual(set(df.repetition), {1, 2})
        for column in ("mae", "error_rate", "mse", "runtime_s", "energy_kwh"):
            self.assertTrue(np.isfinite(df[column]).all(), column)
        self.assertFalse(df.isna().any().any())
        # Meta de otro esquema: se rechaza con mensaje explícito.
        cp_path = os.path.join(root, "MCAR_20", "checkpoint_repetitions.jsonl")
        lines = read_text(cp_path).splitlines(keepends=True)
        with open(cp_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"random_state": 42,
                                "results_schema": "revision02-v2"}) + "\n")
            f.writelines(lines[1:])
        with self.assertRaisesRegex(ValueError, "otro esquema"):
            export_results.export(root, out)

    def test_resume_is_idempotent(self):
        """Exportar dos veces (o tras --resume) no duplica ni altera nada."""
        root = fixture_root(self.tmp.name)
        cp_path = os.path.join(root, "MCAR_20", "checkpoint_repetitions.jsonl")
        before = read_bytes(cp_path)
        first = os.path.join(self.tmp.name, "first.csv")
        second = os.path.join(self.tmp.name, "second.csv")
        with contextlib.redirect_stdout(io.StringIO()):
            export_results.export(root, first)
            export_results.export(root, second)
        self.assertEqual(read_bytes(first), read_bytes(second))
        self.assertEqual(read_bytes(cp_path), before)
        self.assertEqual(sorted(Checkpoint(cp_path).load().reps), [1, 2])
        df = pd.read_csv(first)
        self.assertEqual(len(df), 3 * len(METHODS) * 2)
        self.assertFalse(df.duplicated(
            subset=["mechanism", "rate", "method", "repetition"]).any())

        # --resume: relanzar la misma corrida no repite ni remide repeticiones.
        cp = Checkpoint(os.path.join(self.tmp.name, "resume.jsonl"))
        cp.validate_meta({
            "random_state": 42, "n_repeats": 2, "n_trials_optuna": 2,
            "mechanism": "MCAR", "missing_rate": 0.2, "test_size": 0.3,
            "inner_cv_splits": 5, "tune_methods": [],
            "results_schema": RESULTS_SCHEMA, "code_version": CODE_VERSION,
        })
        exp = ImputationExperiment(n_folds=5, random_state=42)
        exp.imputation_methods = {"mean": SimpleImputer(strategy="mean")}
        X = np.random.default_rng(0).normal(size=(60, 4))
        with contextlib.redirect_stdout(io.StringIO()):
            exp.run_experiment_repeated_holdout(
                X, n_repeats=2, tune_methods=[], checkpoint=cp, resume=True)
        after_first = read_bytes(cp.path)
        with patch("analysis.measure_energy") as measure, \
                contextlib.redirect_stdout(io.StringIO()):
            exp.run_experiment_repeated_holdout(
                X, n_repeats=2, tune_methods=[], checkpoint=cp, resume=True)
        measure.assert_not_called()
        self.assertEqual(read_bytes(cp.path), after_first)
        self.assertEqual(sorted(cp.load().reps), [1, 2])

    def test_export_handles_sme_nan_and_legacy_literal_nan(self):
        """SME_20: error_rate NaN/null por diseño, NUNCA 0; literal NaN tolerado."""
        root = fixture_root(self.tmp.name, sme=True)
        path = os.path.join(root, "SME_20", "checkpoint_repetitions.jsonl")
        # Checkpoint antiguo escrito con json.dumps(allow_nan=True) -> literal NaN.
        legacy = {
            "rep": 3, "rep_seed": SEEDS[2], "finished_at": "2026-12-16T00:00:00",
            "best_params": {},
            "results": {m: dict.fromkeys(RESULT_METRICS, 0.1) | {
                "error_rate_categorical": float("nan")} for m in METHODS},
            "efficiency": {m: {"runtime_s": 1.0, "energy_kwh": 0.00042}
                           for m in METHODS},
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(legacy, ensure_ascii=False) + "\n")
        self.assertIn("NaN", read_text(path))
        out = os.path.join(self.tmp.name, "sme.csv")
        df = export_results.export(root, out)
        self.assertEqual(sorted(df.mechanism.unique()), ["SME"])
        self.assertEqual(df.error_rate.isna().sum(), len(df),
                         "NaN esperado en cada fila de SME_20, no 0")
        self.assertFalse((df.error_rate == 0).any())
        # NaN esperados y CONTADOS: 3 repeticiones x 3 métodos = 9 filas SME.
        expected_nan = 3 * len(METHODS)
        self.assertEqual(df.error_rate.isna().sum(), expected_nan)
        for column in ("mae", "mse", "runtime_s", "energy_kwh"):
            self.assertTrue(np.isfinite(df[column]).all(), column)
        self.assertEqual(df.isna().sum().sum(), expected_nan)
        self.assertEqual(sorted(df.repetition.unique()), [1, 2, 3])
        self.assertEqual(pd.read_csv(out).shape, df.shape)

    def test_export_handles_failed_method_nan(self):
        """Un método fallido (NaN/null) se exporta como celda vacía, sin romper.

        El test de «0 NaN» de ``test_result_schema`` aplica sólo a fixtures sin
        fallos; un fallo de método deja NaN por diseño en sus métricas.
        """
        root = fixture_root(self.tmp.name)
        path = os.path.join(root, "MCAR_20", "checkpoint_repetitions.jsonl")
        cp = Checkpoint(path)
        results = {m: {k: 0.2 for k in RESULT_METRICS} for m in METHODS}
        results["gain"] = {k: np.nan for k in RESULT_METRICS}
        efficiency = {m: {"runtime_s": 0.4, "energy_kwh": 0.0001}
                      for m in METHODS if m != "gain"}
        cp.append_rep(3, SEEDS[2], results, {}, efficiency=efficiency,
                      failed_methods=["gain"])
        out = os.path.join(self.tmp.name, "con_fallo.csv")
        df = export_results.export(root, out)
        failed = df[(df.method == "gain") & (df.repetition == 3)]
        self.assertEqual(len(failed), 1)
        for column in ("mae", "error_rate", "mse", "runtime_s", "energy_kwh"):
            self.assertTrue(np.isnan(failed.iloc[0][column]), column)
            self.assertNotEqual(failed.iloc[0][column], 0.0)
        csv = pd.read_csv(out)
        row = csv[(csv.method == "gain") & (csv.repetition == 3)]
        self.assertEqual(len(row), 1)
        for column in ("mae", "error_rate", "mse", "runtime_s", "energy_kwh"):
            self.assertTrue(pd.isna(row.iloc[0][column]), column)
        self.assertEqual(Checkpoint(path).load().reps[3]["failed_methods"],
                         ["gain"])

    def test_checkpoint_writes_strict_json(self):
        """Checkpoint.append_rep normaliza np.nan a null (sin literal NaN)."""
        cp = Checkpoint(os.path.join(self.tmp.name, "cp.jsonl"))
        cp.append_rep(1, SEEDS[0], {"mean": dict.fromkeys(RESULT_METRICS, np.nan)},
                      {}, efficiency={"mean": {"runtime_s": 1.0,
                                               "energy_kwh": np.nan}})
        text = read_text(cp.path)
        self.assertNotIn("NaN", text)
        self.assertIn("null", text)
        record = cp.load().reps[1]
        self.assertIsNone(record["results"]["mean"]["error_rate_categorical"])
        self.assertIsNone(record["efficiency"]["mean"]["energy_kwh"])
        self.assertEqual(record["efficiency"]["mean"]["runtime_s"], 1.0)
        # El exportador tolera igualmente un literal NaN heredado.
        self.assertIsNone(export_results._loads('{"x": NaN}')["x"])

    def test_energy_is_wired_to_production(self):
        """`analysis.measure_energy` se invoca por (método, repetición) en clases."""
        cp = Checkpoint(os.path.join(self.tmp.name, "cp.jsonl"))
        cp.validate_meta({
            "random_state": 42, "n_repeats": 1, "n_trials_optuna": 2,
            "mechanism": "MCAR", "missing_rate": 0.2, "test_size": 0.3,
            "inner_cv_splits": 5, "tune_methods": [],
            "results_schema": RESULTS_SCHEMA, "code_version": CODE_VERSION,
        })
        exp = ImputationExperiment(n_folds=5, random_state=42)
        exp.imputation_methods = {"mean": SimpleImputer(strategy="mean")}
        calls = []

        def measure(fn):
            calls.append(1)
            fn()  # la medición NO debe saltarse el ajuste ni la evaluación
            return 1.25, 0.00042

        with patch("analysis.measure_energy", side_effect=measure), \
                contextlib.redirect_stdout(io.StringIO()):
            results = exp.run_experiment_repeated_holdout(
                np.random.default_rng(0).normal(size=(60, 4)),
                n_repeats=1, tune_methods=[], checkpoint=cp, resume=True)
        self.assertEqual(len(calls), 1)
        self.assertTrue(np.isfinite(results["by_repeat"]["mean"][0]["mse"]))
        self.assertEqual(results["efficiency"][0]["mean"],
                         {"runtime_s": 1.25, "energy_kwh": 0.00042})
        self.assertEqual(cp.load().reps[1]["efficiency"]["mean"],
                         {"runtime_s": 1.25, "energy_kwh": 0.00042})

    def test_energy_degradation_warns_once_per_process(self):
        """30 reps x 15 métodos no inundan el log con avisos [DEGRADACIÓN]."""
        with patch("analysis._ENERGY_WARNED", False), \
                patch.dict("sys.modules", {"codecarbon": None}), \
                contextlib.redirect_stdout(io.StringIO()) as buf:
            for _ in range(3):
                analysis.measure_energy(lambda: None)
        self.assertEqual(buf.getvalue().count("[DEGRADACIÓN]"), 1)

    def test_stratified_sample_preserves_sector_proportions(self):
        """50 000 tuplas completas estratificadas por sector (dummies N3_*)."""
        rng = np.random.default_rng(0)
        n = 600
        sector = rng.integers(0, 4, size=n)
        dummies = np.eye(4)[sector]
        X = np.column_stack([rng.normal(size=(n, 3)), dummies])
        names = ("N1", "N2", "F16", "N3_Agriculture", "N3_Construction",
                 "N3_Industry", "N3_Services")
        types = clases.missingness.FeatureTypes.from_columns(names)
        with contextlib.redirect_stdout(io.StringIO()):
            idx = clases.stratified_sample_indices(X, types, size=300, seed=42)
        self.assertEqual(len(idx), 300)
        self.assertEqual(len(set(idx)), 300)
        self.assertLess(abs(np.bincount(sector[idx], minlength=4) / 300
                            - np.bincount(sector, minlength=4) / n).max(), 0.02)
        # Sin dummies N3_* (datos sintéticos de tests/--smoke): degrade con aviso.
        plain = clases.missingness.FeatureTypes.from_columns(("N1", "N2"))
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            idx = clases.stratified_sample_indices(X[:, :2], plain,
                                                   size=100, seed=42)
        self.assertIn("muestra aleatoria simple", buf.getvalue())
        self.assertEqual(len(set(idx)), 100)

    def test_main_uses_ola_config_fixed_and_portable_dataset(self):
        """Ruling del presupuesto: sin Optuna por repetición en `main()`."""
        meta = script.build_meta(experiment_config.SCENARIOS_BY_ID["MCAR_20"], 30, [])
        self.assertEqual(meta["tune_methods"], [])
        self.assertEqual(meta["results_schema"], RESULTS_SCHEMA)
        self.assertEqual(meta["n_repeats"], 30)
        source = read_text(os.path.join(ROOT, "imputation_experiment_optuna.py"))
        self.assertIn("stratified_sample_indices", source)
        self.assertIn("tune_methods_list = []", source)
        self.assertIn("measure_energy", read_text(os.path.join(ROOT, "clases.py")))

    def test_pilot_meta_5_to_30_requires_isolating_checkpoint(self):
        """Ejecuta el flujo de la guía: piloto 5 reps -> aislar -> matriz 30 reps.

        Confirma el comportamiento REAL de `Checkpoint.validate_meta` (rechaza
        `n_repeats=5` -> 30) y que el paso documentado (`mv` FUERA de
        `results_v2/`) deja una corrida definitiva exportable. Sin experimentos:
        checkpoints sintéticos construidos con `build_meta` y `append_rep`.
        """
        root = os.path.join(self.tmp.name, "results_v2")
        scenario = experiment_config.SCENARIOS_BY_ID["MCAR_20"]
        meta5 = script.build_meta(scenario, 5, [])
        meta30 = script.build_meta(scenario, 30, [])
        cp = Checkpoint(experiment_state.checkpoint_path("MCAR_20", root=root))
        cp.validate_meta(meta5)
        for rep, seed in enumerate(SEEDS[:5], start=1):
            cp.append_rep(rep, seed, {"mean_mode": {k: 0.1 for k in RESULT_METRICS}},
                          {}, efficiency={"mean_mode": {"runtime_s": 1.0,
                                                        "energy_kwh": 0.001}})

        # (1) Relanzar el mismo escenario con 30 falla: `n_repeats` está en meta.
        with self.assertRaisesRegex(ValueError, "difieren: n_repeats"):
            cp.validate_meta(meta30)
        self.assertEqual(cp.load().meta["n_repeats"], 5)

        # (2) Paso esperado del piloto (guía §3): mover FUERA de results_v2/.
        shutil.move(os.path.join(root, "MCAR_20"),
                    os.path.join(self.tmp.name, "piloto_MCAR_20_5reps"))
        self.assertFalse(os.path.exists(os.path.join(root, "MCAR_20")))

        # (3) Corrida definitiva: checkpoint limpio con n_repeats=30.
        cp30 = Checkpoint(experiment_state.checkpoint_path("MCAR_20", root=root))
        cp30.validate_meta(meta30)
        self.assertEqual(cp30.load().meta["n_repeats"], 30)
        for rep, seed in enumerate(SEEDS[:2], start=1):
            cp30.append_rep(rep, seed,
                            {"mean_mode": {k: 0.1 for k in RESULT_METRICS}},
                            {}, efficiency={"mean_mode": {"runtime_s": 1.0,
                                                          "energy_kwh": 0.001}})
        write_checkpoint(root, "MAR_30", "MAR", 0.3)

        # (4) La exportación final no ve el piloto ni aborta, y sólo contiene
        # las repeticiones de la corrida definitiva.
        out = os.path.join(self.tmp.name, "final.csv")
        with contextlib.redirect_stdout(io.StringIO()):
            rows = export_results.build_rows(root)
            df = export_results.export(root, out)
        self.assertEqual(len(rows), 2 + len(METHODS) * 2)
        self.assertEqual(len(df), len(rows))
        self.assertEqual({r["mechanism"] for r in rows}, {"MCAR", "MAR"})
        self.assertFalse(any(r["mechanism"] == "MCAR" and r["repetition"] > 2
                             for r in rows))
        self.assertEqual(pd.read_csv(out).shape, df.shape)

    def test_export_ignores_unknown_directories(self):
        """Un `<id>.old` archivado NO aborta la exportación (guía §7).

        `validate_meta` sigue siendo estricto si se llama directamente, pero
        `build_rows` filtra por `SCENARIOS_BY_ID` y avisa.
        """
        root = fixture_root(self.tmp.name)
        old_dir = os.path.join(root, "MCAR_20.old")
        shutil.copytree(os.path.join(root, "MCAR_20"), old_dir)
        with self.assertRaisesRegex(ValueError, "Escenario desconocido"):
            export_results.validate_meta({}, "MCAR_20.old", old_dir)

        out = os.path.join(self.tmp.name, "con_old.csv")
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rows = export_results.build_rows(root)
            df = export_results.export(root, out)
        self.assertIn("[AVISO]", buf.getvalue())
        self.assertIn("MCAR_20.old", buf.getvalue())
        self.assertEqual(len(rows), 3 * len(METHODS) * 2)
        self.assertEqual(len(df), len(rows))
        self.assertEqual(sorted(df.mechanism.unique()), ["MAR", "MCAR", "MNAR"])
        again = os.path.join(self.tmp.name, "con_old_again.csv")
        with contextlib.redirect_stdout(io.StringIO()):
            export_results.export(root, again)
        self.assertEqual(read_bytes(out), read_bytes(again))  # idempotente


if __name__ == "__main__":
    unittest.main()
