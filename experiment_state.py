"""Estado persistente del experimento: bloqueo de ejecución y checkpoint."""

import atexit
import json
import math
import numbers
import os
import signal
import socket
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from experiment_config import RESULT_METRICS

LOCK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".experiment.lock")
_LOCK_TOKENS = {}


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
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
                continue
            if host == socket.gethostname() and pid_alive(pid):
                return False, f"pid={pid} host={host}"
            # Otro proceso pudo reemplazar el lock mientras comprobábamos el PID:
            # solo borramos si el contenido sigue siendo exactamente el que leímos.
            try:
                with open(path) as f:
                    current = json.load(f)
            except (OSError, ValueError, TypeError):
                continue
            if current != data:
                continue
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            continue
        token = uuid.uuid4().hex
        with os.fdopen(fd, "w") as f:
            json.dump(
                {
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "timestamp": datetime.now().isoformat(),
                    "token": token,
                },
                f,
            )
        _LOCK_TOKENS[path] = token
        return True, ""
    return False, "no se pudo adquirir el bloqueo tras limpiar un lockfile obsoleto"


def release_experiment_lock(path=LOCK_PATH, token=None):
    """Borra el lockfile solo si todavía pertenece a esta adquisición."""
    expected = token if token is not None else _LOCK_TOKENS.get(path)
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError, TypeError):
        _LOCK_TOKENS.pop(path, None)
        return
    if (
        expected is not None
        and data.get("token") == expected
        and data.get("pid") == os.getpid()
        and data.get("host") == socket.gethostname()
    ):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    _LOCK_TOKENS.pop(path, None)


def install_lock_cleanup(path=LOCK_PATH):
    """Registra limpieza al salir y en SIGINT/SIGTERM."""
    token = _LOCK_TOKENS.get(path)
    atexit.register(release_experiment_lock, path, token)

    def _on_signal(_signum, _frame):
        release_experiment_lock(path, token)
        raise SystemExit(1)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)


# Ruta histórica del checkpoint de la línea base (5 reps), conservada solo por
# compatibilidad: `main()` ya no la usa y `validate_meta` rechaza su esquema.
CHECKPOINT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "imputation_experiment_optuna",
    "checkpoint_repetitions.jsonl",
)

RESULTS_V2_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v2")


def checkpoint_path(scenario_id, root=RESULTS_V2_DIR):
    """Checkpoint versionado por escenario: results_v2/<id>/checkpoint_repetitions.jsonl."""
    if not scenario_id or os.path.basename(scenario_id) != scenario_id:
        raise ValueError(f"Id de escenario inválido para checkpoint: {scenario_id!r}")
    return os.path.join(root, scenario_id, "checkpoint_repetitions.jsonl")


@dataclass
class CheckpointState:
    meta: dict | None = None
    reps: dict[int, dict] = field(default_factory=dict)


def _json_safe(value):
    """Normaliza NaN/Inf a None y escalares numpy a tipos JSON nativos.

    ``append_rep`` recibe métricas de numpy (``np.nan`` en SME_20 cuando no hay
    dummies amputadas). Con ``json.dumps`` por defecto (allow_nan=True) se
    escribiría el literal ``NaN``, que NO es JSON estricto; aquí se escribe
    ``null`` y ``allow_nan=False`` lo garantiza.
    """
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return value
    if not math.isfinite(float(value)):
        return None
    return int(value) if isinstance(value, numbers.Integral) else float(value)


class Checkpoint:
    """Checkpoint JSONL: una línea de metadatos y una por repetición completada."""

    def __init__(self, path=CHECKPOINT_PATH):
        self.path = path

    def _append_record(self, record):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        needs_newline = False
        if os.path.exists(self.path) and os.path.getsize(self.path) > 0:
            with open(self.path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                needs_newline = f.read(1) != b"\n"
        with open(self.path, "a") as f:
            if needs_newline:
                f.write("\n")
            f.write(json.dumps(_json_safe(record), ensure_ascii=False,
                               allow_nan=False) + "\n")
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

    def reset(self):
        """Descarta las repeticiones guardadas, conservando los metadatos."""
        state = self.load()
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w") as f:
            if state.meta is not None:
                f.write(json.dumps(_json_safe(state.meta), ensure_ascii=False,
                                   allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def validate_meta(self, meta):
        stored = self.load().meta
        if stored is None:
            self._append_record(dict(meta))
            return
        # Un checkpoint de otro esquema (p. ej. la línea base de 5 reps) no se
        # migra ni se borra: se rechaza con un mensaje explícito.
        schema_keys = ("results_schema", "code_version")
        if any(stored.get(key) != meta.get(key) for key in schema_keys):
            raise ValueError(
                "El checkpoint pertenece a otro esquema de resultados: "
                f"se esperaba results_schema={meta.get('results_schema')!r}, "
                f"code_version={meta.get('code_version')!r} y se encontró "
                f"results_schema={stored.get('results_schema')!r}, "
                f"code_version={stored.get('code_version')!r} en {self.path}. "
                "No se reutiliza: usa un checkpoint por escenario."
            )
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

    def append_rep(self, rep, rep_seed, results, best_params, efficiency=None,
                   failed_methods=None):
        """Guarda una repetición con el esquema completo ``RESULT_METRICS`` (Task 8).

        Las métricas ausentes se escriben como ``null`` de forma explícita: así
        un checkpoint viejo o un escenario SME_20 sin dummies amputadas no
        introduce un 0 silencioso en ``error_rate_categorical``. ``efficiency``
        es opcional: ``{metodo: {runtime_s, energy_kwh}}`` medido por
        ``analysis.measure_energy`` (Task 10); se normaliza igual que el resto.

        ``failed_methods`` es opcional y retrocompatible: si hay métodos
        fallidos en la repetición (resultados ``null``/NaN) se guarda la lista
        en ``"failed_methods"``; las repeticiones sin fallos y los registros
        antiguos no llevan la clave y ``load()`` los sigue aceptando.
        """
        normalized = {
            method: {key: (result or {}).get(key) for key in RESULT_METRICS}
            for method, result in results.items()
        }
        record = {
            "rep": rep,
            "rep_seed": rep_seed,
            "finished_at": datetime.now().isoformat(),
            "results": normalized,
            "best_params": best_params,
        }
        if failed_methods:
            record["failed_methods"] = list(failed_methods)
        if efficiency is not None:
            record["efficiency"] = {
                method: {key: (values or {}).get(key)
                         for key in ("runtime_s", "energy_kwh")}
                for method, values in efficiency.items()
            }
        self._append_record(record)
