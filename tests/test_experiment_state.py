import json
import os
import socket
import tempfile
import unittest
from unittest.mock import patch

from experiment_state import (
    LOCK_PATH,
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

    def test_release_removes_lock(self):
        acquire_experiment_lock(self.path)
        release_experiment_lock(self.path)
        self.assertFalse(os.path.exists(self.path))

    @patch("experiment_state.atexit.register")
    def test_install_cleanup_registers_atexit(self, mock_register):
        install_lock_cleanup(self.path)
        mock_register.assert_called_once()
