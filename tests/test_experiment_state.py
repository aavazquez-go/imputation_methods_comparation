import json
import os
import socket
import tempfile
import unittest
from unittest.mock import patch

from experiment_config import CODE_VERSION, RESULT_METRICS, RESULTS_SCHEMA
from experiment_state import (
    LOCK_PATH,
    Checkpoint,
    acquire_experiment_lock,
    install_lock_cleanup,
    release_experiment_lock,
)


class LockTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, ".experiment.lock")

    def tearDown(self):
        self.tmp.cleanup()

    def test_acquire_creates_lock_with_pid_and_host(self):
        ok, info = acquire_experiment_lock(self.path)
        self.assertTrue(ok)
        self.assertEqual(info, "")
        with open(self.path) as f:
            data = json.load(f)
        self.assertEqual(data["pid"], os.getpid())
        self.assertEqual(data["host"], socket.gethostname())
        self.assertIn("timestamp", data)

    @patch("experiment_state.pid_alive", return_value=True)
    def test_second_acquire_is_rejected_when_pid_alive(self, _mock):
        acquire_experiment_lock(self.path)
        ok, info = acquire_experiment_lock(self.path)
        self.assertFalse(ok)
        self.assertIn(str(os.getpid()), info)
        self.assertIn(socket.gethostname(), info)

    @patch("experiment_state.pid_alive", return_value=False)
    def test_stale_lock_is_removed_and_reacquired(self, _mock):
        with open(self.path, "w") as f:
            json.dump({"pid": 999999, "host": socket.gethostname(), "timestamp": "old"}, f)
        ok, _ = acquire_experiment_lock(self.path)
        self.assertTrue(ok)
        with open(self.path) as f:
            self.assertEqual(json.load(f)["pid"], os.getpid())

    def test_stale_lock_is_not_deleted_if_replaced_before_unlink(self):
        with open(self.path, "w") as f:
            json.dump({"pid": 999999, "host": socket.gethostname(), "timestamp": "old"}, f)
        calls = {"n": 0}

        def replace_lock(_pid):
            calls["n"] += 1
            if calls["n"] == 1:
                with open(self.path, "w") as f:
                    json.dump({"pid": os.getpid(), "host": socket.gethostname(),
                               "timestamp": "new"}, f)
                return False
            return True

        with patch("experiment_state.pid_alive", side_effect=replace_lock):
            ok, info = acquire_experiment_lock(self.path)
        self.assertFalse(ok)
        self.assertIn(str(os.getpid()), info)
        with open(self.path) as f:
            self.assertEqual(json.load(f)["timestamp"], "new")

    def test_stale_lock_unlink_race_is_tolerated(self):
        with open(self.path, "w") as f:
            json.dump({"pid": 999999, "host": socket.gethostname(), "timestamp": "old"}, f)
        real_unlink = os.unlink

        def unlink_then_race(path):
            real_unlink(path)
            raise FileNotFoundError(path)

        with patch("experiment_state.pid_alive", return_value=False), \
                patch("experiment_state.os.unlink", side_effect=unlink_then_race):
            ok, _ = acquire_experiment_lock(self.path)
        self.assertTrue(ok)

    def test_release_does_not_delete_lock_owned_by_another_host(self):
        ok, _ = acquire_experiment_lock(self.path)
        self.assertTrue(ok)
        with open(self.path) as f:
            data = json.load(f)
        foreign = {**data, "host": "otra", "token": "otro-token"}
        with open(self.path, "w") as f:
            json.dump(foreign, f)
        release_experiment_lock(self.path)
        self.assertTrue(os.path.exists(self.path))
        with open(self.path) as f:
            self.assertEqual(json.load(f), foreign)

    def test_release_removes_lock(self):
        acquire_experiment_lock(self.path)
        release_experiment_lock(self.path)
        self.assertFalse(os.path.exists(self.path))

    @patch("experiment_state.atexit.register")
    def test_install_cleanup_registers_atexit(self, mock_register):
        install_lock_cleanup(self.path)
        mock_register.assert_called_once()


META = {
    "random_state": 42,
    "n_repeats": 3,
    "n_trials_optuna": 2,
    "mechanism": "MCAR",
    "missing_rate": 0.2,
    "test_size": 0.3,
    "inner_cv_splits": 5,
    "tune_methods": ["gain"],
    "results_schema": RESULTS_SCHEMA,
    "code_version": CODE_VERSION,
}


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "checkpoint.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def test_empty_checkpoint_loads_empty_state(self):
        state = Checkpoint(self.path).load()
        self.assertIsNone(state.meta)
        self.assertEqual(state.reps, {})

    def test_append_then_load_preserves_meta_and_reps(self):
        cp = Checkpoint(self.path)
        cp.validate_meta(META)
        cp.append_rep(1, 111, {"mean": {"mse": 0.1}}, {"gain": {"epochs": 3}})
        cp.append_rep(2, 222, {"mean": {"mse": 0.2}}, {})
        state = Checkpoint(self.path).load()
        self.assertEqual(state.meta, META)
        self.assertEqual(sorted(state.reps), [1, 2])
        self.assertEqual(state.reps[2]["rep_seed"], 222)
        self.assertEqual(state.reps[1]["best_params"], {"gain": {"epochs": 3}})
        self.assertIn("finished_at", state.reps[1])
        # Task 8: el checkpoint normaliza cada resultado a RESULT_METRICS.
        self.assertEqual(set(state.reps[1]["results"]["mean"]),
                         set(RESULT_METRICS))
        self.assertEqual(state.reps[1]["results"]["mean"]["mse"], 0.1)
        self.assertIsNone(state.reps[1]["results"]["mean"]["error_rate_categorical"])

    def test_append_rep_with_failed_methods_and_legacy_compatibility(self):
        cp = Checkpoint(self.path)
        cp.validate_meta(META)
        cp.append_rep(1, 111, {"mean": {"mse": 0.1}},
                      {}, failed_methods=["transformer", "bagging_mlp"])
        cp.append_rep(2, 222, {"mean": {"mse": 0.2}}, {})
        state = cp.load()
        self.assertEqual(state.reps[1]["failed_methods"],
                         ["transformer", "bagging_mlp"])
        self.assertNotIn("failed_methods", state.reps[2])

        # Registro antiguo (sin la clave failed_methods) sigue cargando igual.
        legacy = {
            "rep": 3, "rep_seed": 333, "finished_at": "2026-12-16T00:00:00",
            "best_params": {},
            "results": {"mean": {key: 0.3 for key in RESULT_METRICS}},
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(legacy) + "\n")
        state = cp.load()
        self.assertEqual(sorted(state.reps), [1, 2, 3])
        self.assertNotIn("failed_methods", state.reps[3])
        self.assertEqual(state.reps[3]["results"]["mean"]["mse"], 0.3)

    def test_truncated_last_line_is_ignored(self):
        cp = Checkpoint(self.path)
        cp.validate_meta(META)
        cp.append_rep(1, 111, {"mean": {"mse": 0.1}}, {})
        with open(self.path, "a") as f:
            f.write('{"rep": 2, "rep_seed":')
        state = Checkpoint(self.path).load()
        self.assertEqual(sorted(state.reps), [1])

    def test_append_repairs_truncated_last_line(self):
        cp = Checkpoint(self.path)
        cp.validate_meta(META)
        cp.append_rep(1, 111, {"mean": {"mse": 0.1}}, {})
        with open(self.path, "a") as f:
            f.write('{"rep": 2, "rep_seed":')
        cp.append_rep(2, 222, {"mean": {"mse": 0.2}}, {})
        state = Checkpoint(self.path).load()
        self.assertEqual(sorted(state.reps), [1, 2])
        self.assertEqual(state.reps[2]["rep_seed"], 222)

    def test_validate_meta_rejects_different_n_trials(self):
        cp = Checkpoint(self.path)
        cp.validate_meta(META)
        with self.assertRaises(ValueError):
            cp.validate_meta({**META, "n_trials_optuna": 20})

    def test_validate_meta_rejects_different_n_repeats(self):
        """Task 10: piloto de 5 reps NO se reanuda con 30 (n_repeats va en meta)."""
        cp = Checkpoint(self.path)
        cp.validate_meta({**META, "n_repeats": 5})
        with self.assertRaisesRegex(ValueError, "difieren: n_repeats"):
            cp.validate_meta({**META, "n_repeats": 30})
        self.assertEqual(Checkpoint(self.path).load().meta["n_repeats"], 5)

    def test_validate_meta_rejects_foreign_schema(self):
        # Un checkpoint de la línea base (sin results_schema/code_version) no se migra.
        legacy = {
            "random_state": 42,
            "n_repeats": 5,
            "n_trials_optuna": 20,
            "missing_rate": 0.2,
            "test_size": 0.3,
            "inner_cv_splits": 5,
            "tune_methods": ["miss_forest", "mice_hgb", "soft_impute", "gain"],
        }
        cp = Checkpoint(self.path)
        cp.validate_meta(legacy)
        with self.assertRaisesRegex(ValueError, "otro esquema"):
            cp.validate_meta(META)
        with self.assertRaisesRegex(ValueError, "otro esquema"):
            cp.validate_meta({**META, "results_schema": "otro-esquema"})
        # Ni se borra ni se migra silenciosamente el checkpoint ajeno.
        self.assertEqual(Checkpoint(self.path).load().meta, legacy)

    def test_append_creates_parent_directory(self):
        nested = os.path.join(self.tmp.name, "resultados", "cp.jsonl")
        cp = Checkpoint(nested)
        cp.validate_meta(META)
        cp.append_rep(1, 111, {}, {})
        self.assertTrue(os.path.exists(nested))

    @patch("experiment_state.os.fsync")
    def test_append_uses_fsync(self, mock_fsync):
        cp = Checkpoint(self.path)
        cp.validate_meta(META)
        mock_fsync.reset_mock()
        cp.append_rep(1, 111, {}, {})
        mock_fsync.assert_called_once()
