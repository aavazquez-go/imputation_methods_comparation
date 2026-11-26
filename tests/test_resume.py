import json
import os
import tempfile
import unittest

import numpy as np
from sklearn.impute import SimpleImputer

from clases import ImputationExperiment
from experiment_state import Checkpoint


def make_experiment():
    exp = ImputationExperiment(n_folds=5, random_state=42)
    exp.imputation_methods = {"mean": SimpleImputer(strategy="mean")}
    return exp


def tiny_X():
    return np.random.default_rng(0).normal(size=(60, 4))


META = {
    "random_state": 42, "n_repeats": 3, "n_trials_optuna": 2,
    "missing_rate": 0.2, "test_size": 0.3, "inner_cv_splits": 5,
    "tune_methods": [],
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

    def test_resume_false_ignores_checkpoint(self):
        self.run_three(self.path, resume=False)
        recs = [r for r in self.read_records() if "rep" in r]
        self.assertEqual([r["rep"] for r in recs], [1, 2, 3])


class PlotGuardTests(unittest.TestCase):
    def test_plot_history_without_studies_returns_none(self):
        exp = make_experiment()
        exp.studies = {}
        self.assertIsNone(exp.plot_optuna_history("gain", repeat_idx=-1))
        self.assertIsNone(exp.plot_optuna_param_importances("gain", repeat_idx=-1))
