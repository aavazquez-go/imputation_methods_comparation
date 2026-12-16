import contextlib
import io
import os
import unittest
from unittest.mock import patch

import experiment_config
import experiment_state
import imputation_experiment_optuna as script


class ParseArgsTests(unittest.TestCase):
    def test_parse_args_pilot(self):
        args = experiment_config.parse_args(["--pilot", "--scenario", "MAR_30"])
        self.assertTrue(args.pilot)
        self.assertEqual(args.scenario, "MAR_30")
        self.assertEqual(args.n_repeats, experiment_config.PILOT_N_REPEATS)
        self.assertLess(experiment_config.PILOT_N_REPEATS, experiment_config.N_REPEATS)
        # --n-repeats explícito gana a --pilot
        self.assertEqual(
            experiment_config.parse_args(["--pilot", "--n-repeats", "7"]).n_repeats, 7
        )
        self.assertEqual(
            experiment_config.parse_args([]).n_repeats, experiment_config.N_REPEATS
        )

    def test_parse_args_dry_run_smoke(self):
        dry = experiment_config.parse_args(["--dry-run"])
        smoke = experiment_config.parse_args(["--smoke"])
        self.assertTrue(dry.dry_run)
        self.assertFalse(dry.smoke)
        self.assertTrue(smoke.smoke)
        self.assertFalse(smoke.dry_run)
        self.assertEqual(dry.scenario, "MCAR_20")
        self.assertEqual(len(experiment_config.SCENARIOS_BY_ID), 13)
        self.assertIn("SME_20", experiment_config.SCENARIOS_BY_ID)

        # --dry-run no ejecuta nada: ni lock, ni dataset, ni checkpoint, ni resultados
        root = experiment_state.RESULTS_V2_DIR
        before = sorted(os.listdir(root)) if os.path.isdir(root) else None
        with patch("experiment_state.acquire_experiment_lock") as lock, \
                patch("pandas.read_csv") as read_csv, \
                patch("experiment_state.Checkpoint") as cp, \
                contextlib.redirect_stdout(io.StringIO()):
            script.main(dry)
        lock.assert_not_called()
        read_csv.assert_not_called()
        cp.assert_not_called()
        after = sorted(os.listdir(root)) if os.path.isdir(root) else None
        self.assertEqual(after, before)


class ScenarioCheckpointTests(unittest.TestCase):
    def test_checkpoint_path_per_scenario(self):
        mcar = experiment_state.checkpoint_path("MCAR_20")
        mnar = experiment_state.checkpoint_path("MNAR_50")
        self.assertNotEqual(mcar, mnar)
        self.assertEqual(os.path.basename(mcar), "checkpoint_repetitions.jsonl")
        self.assertEqual(os.path.basename(os.path.dirname(mcar)), "MCAR_20")
        self.assertEqual(os.path.basename(os.path.dirname(mnar)), "MNAR_50")
        self.assertEqual(
            os.path.basename(os.path.dirname(os.path.dirname(mcar))), "results_v2"
        )
        # El checkpoint de la línea base (5 reps) sigue intacto y no se reutiliza.
        self.assertNotEqual(mcar, experiment_state.CHECKPOINT_PATH)
        self.assertTrue(os.path.exists(experiment_state.CHECKPOINT_PATH))
