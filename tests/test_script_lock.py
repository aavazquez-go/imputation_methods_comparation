import unittest
from unittest.mock import patch

import pandas as pd

import experiment_state
import imputation_experiment_optuna as script


class ScriptLockTests(unittest.TestCase):
    @patch("experiment_state.acquire_experiment_lock", return_value=(False, "pid=42 host=otra"))
    @patch("pandas.read_csv", side_effect=AssertionError("no debe leer el dataset"))
    def test_main_exits_when_lock_held(self, _read_csv, _lock):
        with self.assertRaises(SystemExit) as ctx:
            script.main()
        self.assertEqual(ctx.exception.code, 1)

    @patch("experiment_state.acquire_experiment_lock", return_value=(True, ""))
    @patch("experiment_state.install_lock_cleanup")
    @patch("experiment_state.Checkpoint")
    @patch("pandas.read_csv", return_value=pd.DataFrame({"a": [1.0, 2.0]}))
    def test_main_builds_expected_meta(self, _read_csv, mock_cp, _cleanup, _lock):
        mock_cp.return_value.load.return_value.reps = {}
        with patch("imputation_experiment_optuna.ImputationExperiment") as mock_exp:
            script.main()
        run_kwargs = mock_exp.return_value.run_experiment_repeated_holdout.call_args.kwargs
        self.assertIs(run_kwargs["checkpoint"], mock_cp.return_value)
        kwargs = mock_cp.return_value.validate_meta.call_args.args[0]
        self.assertEqual(kwargs["random_state"], script.SEED)
        self.assertEqual(kwargs["n_repeats"], script.N_REPEATS)
        self.assertEqual(kwargs["n_trials_optuna"], script.N_TRIALS_OPTUNA)
        self.assertEqual(kwargs["mechanism"], "MCAR")
        self.assertEqual(kwargs["missing_rate"], 0.2)
        self.assertEqual(kwargs["results_schema"], script.experiment_config.RESULTS_SCHEMA)
        self.assertEqual(kwargs["code_version"], script.experiment_config.CODE_VERSION)
        self.assertEqual(mock_cp.call_args.args[0],
                         experiment_state.checkpoint_path("MCAR_20"))
        # Ruling del presupuesto (Task 10): OLA_CONFIG fijo, sin Optuna por repetición.
        self.assertEqual(kwargs["tune_methods"], [])
