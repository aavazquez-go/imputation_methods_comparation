"""Estado persistente del experimento: bloqueo de ejecución y checkpoint."""

import atexit
import json
import os
import signal
import socket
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
