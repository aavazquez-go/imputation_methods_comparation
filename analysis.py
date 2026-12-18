"""Tests estadísticos y eficiencia energética de la revisión 02 (Task 9).

Consume ``ImputationExperiment.repeated_results['by_repeat']``: un dict
``{metodo: [dict de metricas por repeticion]}`` donde la posición de la lista
es la repetición del hold-out 70/30. Por tanto, las muestras están PAREADAS:
la fila ``n`` de la matriz reúne a todos los métodos sobre la misma partición.
Los NaN/None significan «métrica no medible» (p. ej. ``error_rate_categorical``
en SME_20) y se omiten descartando la repetición incompleta, nunca como 0.

Interfaces (plan):
``friedman_nemenyi(by_repeat) -> dict``, ``holm_wilcoxon(by_repeat, a, b) -> float``,
``measure_energy(fn) -> (runtime_s, energy_kwh)`` y ``letter_value_plot(df, path)``.

Eficiencia energética: los tiempos ``fit_time``/``impute_time`` ya los produce
``clases._evaluate_final_holdout`` (Task 8) y el reporte los agrega; aquí se
mide además ``runtime_s``/``energy_kwh`` de un callable con codecarbon.

    DEGRADACIÓN LIMPIA / medición real en la máquina destino
    ---------------------------------------------------------
    ``measure_energy`` importa codecarbon de forma diferida y usa
    ``OfflineEmissionsTracker`` (sin red, sin API, sin fichero emissions.csv).
    En esta máquina NO está instalado y no hay NVML/GPU (restricción del plan:
    no instalar paquetes pesados ni ejecutar experimentos aquí): se imprime un
    único aviso ``[DEGRADACIÓN]``, ``runtime_s`` se mide siempre con
    ``perf_counter`` y ``energy_kwh`` vale NaN («no medido», jamás un 0
    silencioso). En la máquina destino, con ``pip install -r requeriments.txt``
    y la GPU/CUDA 12.5 visibles, el tracker arranca y devuelve el consumo real
    (CPU+GPU+RAM) en kWh. Un fallo de arranque/lectura del tracker (NVML
    ausente, versión incompatible) degrada igualmente, sin abortar el callable.
    Task 10 cablea ``measure_energy`` en ``clases.run_experiment_repeated_holdout``:
    se invoca por (método, repetición), así que el aviso de degradación se emite
    UNA SOLA VEZ por proceso (``_warn_degradation``), no 15×30×13 veces. La guía
    ``GUIA_EJECUCION_REVISION02.md`` documenta el caso «codecarbon sin NVML».
"""

import os
import time
import warnings

import numpy as np
from scipy import stats

from experiment_config import RESULT_METRICS

# Métrica de CONTRASTE DIAGNÓSTICO (ruling de la ola final), no primaria del
# paper: las primarias son MAE sobre continuas y tasa de error sobre dummies.
# Se mantiene `mse` por no alterar interfaces aprobadas; la alineación con las
# primarias queda PENDIENTE de la pasada posterior a la corrida remota y se
# documenta en la cabecera del reporte (clases.py) y en la checklist del paper.
DEFAULT_METRIC = 'mse'
ALPHA = 0.05


def _series(values, metric):
    """Serie float de una métrica por repetición (NaN = no medible/ausente)."""
    out = []
    for record in values:
        try:
            value = float(record.get(metric))
        except (AttributeError, KeyError, TypeError, ValueError):
            value = np.nan
        out.append(value if np.isfinite(value) else np.nan)
    return np.asarray(out, dtype=float)


def _paired_matrix(by_repeat, metric):
    """Matriz (repeticiones, métodos) con sólo las filas completas y finitas.

    Los métodos con menos entradas (reanudación/checkpoint) se rellenan con NaN
    al final para no desplazar las repeticiones de los demás.
    """
    n_repeats = max((len(v) for v in by_repeat.values()), default=0)
    methods, columns = [], []
    for method, values in by_repeat.items():
        series = _series(values, metric)
        if not np.isfinite(series).any():
            continue  # métrica no medible en ese método: no cuenta como grupo
        methods.append(method)
        columns.append(np.pad(series, (0, n_repeats - len(series)),
                              constant_values=np.nan))
    matrix = np.array(columns, dtype=float).T if columns else np.empty((n_repeats, 0))
    return methods, matrix[np.isfinite(matrix).all(axis=1)]


def wilcoxon_pvalues(by_repeat, metric=DEFAULT_METRIC):
    """``{(a, b): p}`` de Wilcoxon signed-rank sin corregir, para todos los pares."""
    methods, matrix = _paired_matrix(by_repeat, metric)
    pvalues = {}
    for i, a in enumerate(methods):
        for j in range(i + 1, len(methods)):
            x, y = matrix[:, i], matrix[:, j]
            key = (a, methods[j])
            if len(x) < 2 or np.allclose(x - y, 0):
                pvalues[key] = 1.0  # sin repeticiones o sin diferencias
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    p = float(stats.wilcoxon(x, y).pvalue)
            except (ValueError, RuntimeError):
                p = 1.0  # muestra degenerada: no hay evidencia de diferencia
            pvalues[key] = p if np.isfinite(p) else 1.0
    return pvalues


def holm_wilcoxon_family(by_repeat, metric=DEFAULT_METRIC):
    """``{(a, b): p_ajustado}`` con Holm step-down sobre toda la familia de pares."""
    raw = wilcoxon_pvalues(by_repeat, metric)
    n_tests = len(raw)
    adjusted = {}
    running = 0.0
    for rank, key in enumerate(sorted(raw, key=raw.get), start=1):
        # Holm es monótono: el máximo acumulado preserva el orden de los p crudos.
        running = max(running, min(1.0, (n_tests - rank + 1) * raw[key]))
        adjusted[key] = running
    return adjusted


def holm_wilcoxon(by_repeat, a, b, metric=DEFAULT_METRIC):
    """p de Wilcoxon con corrección de Holm para el par ``(a, b)``.

    La corrección se calcula sobre la familia completa de comparaciones
    pareadas de ``by_repeat`` (no sobre un único test). Devuelve NaN si el par
    no existe o no hay repeticiones comparables.
    """
    family = holm_wilcoxon_family(by_repeat, metric)
    return float(family.get((a, b), family.get((b, a), np.nan)))


def friedman_nemenyi(by_repeat, metric=DEFAULT_METRIC, alpha=ALPHA):
    """Friedman sobre repeticiones pareadas + post-hoc de Nemenyi.

    Devuelve un dict con ``available``/``reason`` (degradación explícita si
    faltan métodos o repeticiones), ``friedman_statistic``/``friedman_pvalue``,
    ``mean_ranks``, ``critical_difference`` (CD en unidades de rango medio) y
    ``nemenyi`` = ``{(a, b): p}`` vía ``studentized_range``. Los p de Nemenyi
    se complementan, para el reporte, con ``holm_wilcoxon_family`` (alternativa
    Wilcoxon + Holm admitida por el plan). ``RESULT_METRICS`` fija las métricas
    válidas; por defecto se contrasta ``mse``.
    """
    methods, matrix = _paired_matrix(by_repeat, metric)
    k, n = len(methods), matrix.shape[0]
    result = {
        'metric': metric, 'methods': methods, 'n_repeats': int(n), 'alpha': alpha,
        'friedman_statistic': np.nan, 'friedman_pvalue': np.nan,
        'mean_ranks': {}, 'critical_difference': np.nan,
        'nemenyi': {}, 'available': False, 'reason': '',
    }
    if metric not in RESULT_METRICS:
        result['reason'] = f'métrica {metric} fuera de RESULT_METRICS'
        return result
    if k < 3:
        result['reason'] = f'Friedman requiere al menos 3 métodos (hay {k})'
        return result
    if n < 2:
        result['reason'] = f'se requieren al menos 2 repeticiones pareadas (hay {n})'
        return result
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            statistic, pvalue = stats.friedmanchisquare(*matrix.T)
            ranks = stats.rankdata(matrix, axis=1).mean(axis=0)
            q_alpha = stats.studentized_range.ppf(1 - alpha, k, np.inf)
        if not (np.isfinite(statistic) and np.isfinite(pvalue)):
            raise ValueError('sin variabilidad entre métodos')
        # Error estándar de la diferencia de rangos medios (Nemenyi, k grupos, N bloques).
        se = np.sqrt(k * (k + 1) / (6 * n))
        nemenyi = {}
        for i, a in enumerate(methods):
            for j in range(i + 1, k):
                q = abs(ranks[i] - ranks[j]) / se
                nemenyi[(a, methods[j])] = float(
                    stats.studentized_range.sf(q, k, np.inf))
        result.update({
            'friedman_statistic': float(statistic),
            'friedman_pvalue': float(pvalue),
            'mean_ranks': {m: float(r) for m, r in zip(methods, ranks)},
            'critical_difference': float(q_alpha * se),
            'nemenyi': nemenyi,
            'available': True,
        })
    except (ValueError, RuntimeError, TypeError) as exc:
        result['reason'] = f'no se pudo calcular Friedman/Nemenyi: {exc}'
    return result


# `measure_energy` se llama por (método, repetición) en la matriz completa:
# un solo aviso por proceso evita inundar `experiment.log` con [DEGRADACIÓN].
_ENERGY_WARNED = False


def _warn_degradation(message):
    """Imprime el aviso de degradación una sola vez por proceso."""
    global _ENERGY_WARNED
    if _ENERGY_WARNED:
        return
    _ENERGY_WARNED = True
    print(f'[DEGRADACIÓN] {message}')


def _energy_tracker():
    """Tracker offline de codecarbon, o None (con aviso) si no está disponible."""
    try:
        from codecarbon import OfflineEmissionsTracker
    except Exception as exc:
        _warn_degradation(f'codecarbon no disponible ({exc}): runtime_s se mide '
                          'siempre, energy_kwh = NaN (no medido)')
        return None
    try:
        # Offline: sin red ni API; save_to_file=False evita emissions.csv.
        return OfflineEmissionsTracker(country_iso_code='ESP',
                                       measure_power_secs=1,
                                       log_level='error', save_to_file=False)
    except Exception as exc:
        _warn_degradation(f'codecarbon sin NVML/GPU o incompatible ({exc}): '
                          'energy_kwh = NaN (no medido); se activará en la '
                          'máquina destino')
        return None


def _energy_kwh(tracker, data):
    """``energy_consumed`` (kWh) del EmissionsData, o el acumulado del tracker."""
    for obj in (data, getattr(tracker, 'final_emissions_data', None)):
        value = getattr(obj, 'energy_consumed', None)
        if value is not None:
            return float(value)
    total = getattr(getattr(tracker, '_total_energy', None), 'kWh', None)
    return float(total) if total is not None else float('nan')


def measure_energy(fn):
    """Ejecuta ``fn`` una vez y devuelve ``(runtime_s, energy_kwh)`` (floats).

    ``runtime_s`` siempre se mide con ``time.perf_counter``. ``energy_kwh`` es
    el consumo real de codecarbon en la máquina destino, o NaN con un aviso
    ``[DEGRADACIÓN]`` si falta codecarbon/NVML (aquí, por diseño). Las
    excepciones de ``fn`` se propagan, cerrando antes el tracker.
    """
    tracker = _energy_tracker()
    if tracker is not None:
        try:
            tracker.start()
        except Exception as exc:
            _warn_degradation(f'no se pudo iniciar codecarbon ({exc}): '
                              'energy_kwh = NaN (no medido)')
            tracker = None
    energy_kwh = float('nan')
    start = time.perf_counter()
    try:
        fn()
    finally:
        runtime_s = float(time.perf_counter() - start)
        if tracker is not None:
            try:
                energy_kwh = _energy_kwh(tracker, tracker.stop())
            except Exception as exc:
                _warn_degradation(f'no se pudo leer la energía ({exc}): '
                                  'energy_kwh = NaN (no medido)')
            if not np.isfinite(energy_kwh):
                _warn_degradation('codecarbon no devolvió energía: '
                                  'energy_kwh = NaN (no medido)')
    return runtime_s, float(energy_kwh)


def letter_value_plot(df, path, metric='runtime_s'):
    """Letter-Value plot (boxenplot) por método, como la Fig. 2 del OLA.

    ``df`` son los resultados en formato largo (columnas ``method``/``Método`` y
    la métrica); sirve tanto el CSV de exportación con ``runtime_s`` como el
    detalle por repetición con ``fit_time``/``impute_time`` (Task 8), a los que
    se recurre si ``metric`` no está. Guarda un PNG en ``path`` y cierra la
    figura: no muestra ventanas ni escribe artefactos fuera de ``path``.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    method_col = 'method' if 'method' in df.columns else 'Método'
    if method_col not in df.columns:
        raise ValueError('letter_value_plot requiere columna method/Método')
    if metric not in df.columns:
        fallback = next((c for c in ('runtime_s', 'fit_time', 'impute_time')
                         if c in df.columns), None)
        if fallback is None:
            raise ValueError('letter_value_plot requiere una columna de tiempos')
        metric = fallback
    n_methods = df[method_col].nunique()
    fig, ax = plt.subplots(figsize=(max(8, 0.7 * n_methods), 6))
    sns.boxenplot(data=df, x=method_col, y=metric, ax=ax, color='#2C5530')
    ax.set_title(f'Letter-Value plot: {metric} por método (Fig. 2 del OLA)',
                 fontweight='bold')
    ax.set_xlabel('Método')
    ax.set_ylabel(metric)
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return ax
