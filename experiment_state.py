"""Estado persistente del experimento: bloqueo de ejecución y checkpoint."""

import atexit
import json
import os
import signal
import socket
from dataclasses import dataclass, field
from datetime import datetime

LOCK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".experiment.lock")


def pid_alive(pid):
    """True si el proceso sigue existiendo; PermissionError cuenta como vivo."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_experiment_lock(path=LOCK_PATH):
    """Crea el lockfile de forma atómica. Devuelve (ok, info)."""
    for _attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                with open(path) as f:
                    data = json.load(f)
                pid = int(data["pid"])
                host = data["host"]
            except (OSError, ValueError, TypeError, KeyError):
                os.unlink(path)
                continue
            if host == socket.gethostname() and pid_alive(pid):
                return False, f"pid={pid} host={host}"
            os.unlink(path)
            continue
        with os.fdopen(fd, "w") as f:
            json.dump(
                {
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "timestamp": datetime.now().isoformat(),
                },
                f,
            )
        return True, ""
    return False, "no se pudo adquirir el bloqueo tras limpiar un lockfile obsoleto"


def release_experiment_lock(path=LOCK_PATH):
    """Borra el lockfile si existe."""
    if os.path.exists(path):
        os.unlink(path)


def install_lock_cleanup(path=LOCK_PATH):
    """Registra limpieza al salir y en SIGINT/SIGTERM."""
    atexit.register(release_experiment_lock, path)

    def _on_signal(_signum, _frame):
        release_experiment_lock(path)
        raise SystemExit(1)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)


CHECKPOINT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "imputation_experiment_optuna",
    "checkpoint_repetitions.jsonl",
)


@dataclass
class CheckpointState:
    meta: dict | None = None
    reps: dict[int, dict] = field(default_factory=dict)


class Checkpoint:
    """Checkpoint JSONL: una línea de metadatos y una por repetición completada."""

    def __init__(self, path=CHECKPOINT_PATH):
        self.path = path

    def _append_record(self, record):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def load(self):
        state = CheckpointState()
        if not os.path.exists(self.path):
            return state
        with open(self.path) as f:
            for line in f:
                try:
                    record = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if not isinstance(record, dict):
                    continue
                if state.meta is None and "random_state" in record:
                    state.meta = record
                elif "rep" in record:
                    try:
                        state.reps[int(record["rep"])] = record
                    except (ValueError, TypeError, KeyError):
                        continue
        return state

    def validate_meta(self, meta):
        stored = self.load().meta
        if stored is None:
            self._append_record(dict(meta))
            return
        differing = [
            key
            for key in sorted(set(meta) | set(stored))
            if meta.get(key) != stored.get(key)
        ]
        if differing:
            raise ValueError(
                "El checkpoint pertenece a otra configuración; "
                f"difieren: {', '.join(differing)}"
            )

    def append_rep(self, rep, rep_seed, results, best_params):
        self._append_record(
            {
                "rep": rep,
                "rep_seed": rep_seed,
                "finished_at": datetime.now().isoformat(),
                "results": results,
                "best_params": best_params,
            }
        )
