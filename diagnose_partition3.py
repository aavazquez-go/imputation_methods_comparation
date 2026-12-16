#!/usr/bin/env python3
"""Diagnóstico de la repetición atípica 3 (C43/C46) — se ejecuta en la máquina destino.

Reproduce la partición con la semilla EXACTA del checkpoint de 5 reps
(``654571518``, repetición 3), caracteriza la distribución de celdas amputadas
frente a las demás repeticiones de ``default_rng(42)``, comprueba la
extrapolación en columnas de rango degenerado (``SafeMinMaxScaler`` de
``clases.py``) y vuelca las métricas por método disponibles en
``docs/analisis_particion_atipica.md`` del repo del paper.

El diagnóstico usa las MISMAS funciones de producción que la matriz:
``stratified_sample_indices``, ``SafeMinMaxScaler``, ``missingness.ampute`` y
el escalado ANTES de amputar de la Task 8. NO ejecuta experimentos, NO escribe
checkpoints ni resultados: sólo LEE el dataset, los checkpoints ya existentes y
reescribe el bloque marcado del informe.

Uso en la máquina destino (la guía da la ruta exacta)::

    .venv/bin/python diagnose_partition3.py --paper /ruta/al/repo-del-paper

Comprobación local SIN dataset real, GPU ni resultados::

    .venv/bin/python diagnose_partition3.py --smoke
"""

import argparse
import math
import os
import sys
from dataclasses import dataclass

# clases.py importa TensorFlow para GAIN; el diagnóstico no lo necesita.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

import experiment_config
import export_results
import missingness
from clases import SafeMinMaxScaler, stratified_sample_indices
from experiment_config import N_REPEATS, RESULT_METRICS, SEED, TEST_SIZE
from missingness import FeatureTypes

ROOT = os.path.dirname(os.path.abspath(__file__))
ATYPICAL_REP = 3
ATYPICAL_SEED = 654571518
BASELINE_SEEDS = (89250953, 773956048, 654571518, 438878439, 433015235)
SCENARIO_ID = "MCAR_20"  # mecanismo/tasa de la línea base de 5 reps
BEGIN_MARK = "<!-- INICIO DIAGNOSTICO -->"
END_MARK = "<!-- FIN DIAGNOSTICO -->"
TOL = 1e-9
SAMPLE_SIZE = 50000  # ruling del presupuesto, igual que main()
SYNTH_ROWS = 200

SYNTH_COLUMNS = ("N1", "N2", "F1", "F2", "N3_A", "N3_B")


@dataclass
class RepStats:
    """Caracterización de una repetición reproducida (sin imputar nada)."""

    rep: int
    seed: int
    n_train: int
    n_test: int
    degenerate: tuple
    test_outside: int
    degenerate_outside: int
    test_max_excursion: float
    test_rate_by_col: np.ndarray
    train_rate_by_col: np.ndarray
    amputed_cells: int
    amputed_outside: int
    amputed_std: float
    amputed_max_abs: float


def rep_seeds(n_repeats=N_REPEATS):
    """Semillas de ``default_rng(SEED)``; exige que la 3ª sea la atípica."""
    seeds = [int(s) for s in
             np.random.default_rng(SEED).integers(0, 10**9, size=n_repeats)]
    if len(seeds) < ATYPICAL_REP or seeds[ATYPICAL_REP - 1] != ATYPICAL_SEED:
        raise ValueError("El generador de semillas ya no reproduce la "
                         f"repetición {ATYPICAL_REP} ({ATYPICAL_SEED})")
    if tuple(seeds[:len(BASELINE_SEEDS)]) != BASELINE_SEEDS:
        raise ValueError("Las 5 semillas de la línea base dejaron de ser el "
                         "prefijo del generador")
    return seeds


def synthetic_data():
    """200x6 sintético: 4 numéricas, 1 dummy y 1 columna de rango degenerado.

    La columna constante fuerza la ruta de ``SafeMinMaxScaler`` sin dataset
    real; las columnas normales producen extrapolación fuera de [0,1] en test.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(SYNTH_ROWS, 6))
    X[:, 4] = (rng.random(SYNTH_ROWS) < 0.4).astype(float)
    X[:, 5] = 1.0
    return X, FeatureTypes.from_columns(SYNTH_COLUMNS)


def load_data(path):
    """Dataset real: tuplas completas y muestra estratificada de 50 000."""
    df = pd.read_csv(path)
    types = FeatureTypes.from_columns(df.columns)
    X = df.values.astype(float)
    X = X[~np.isnan(X).any(axis=1)]
    idx = stratified_sample_indices(X, types, size=SAMPLE_SIZE, seed=SEED)
    return X[idx], types


def partition(X, seed):
    """Split 70/30 con ``default_rng(seed)``, idéntico a ``clases.py``."""
    rng = np.random.default_rng(seed)
    idx = np.arange(X.shape[0])
    rng.shuffle(idx)
    n_tr = int((1 - TEST_SIZE) * X.shape[0])
    return X[idx[:n_tr]], X[idx[n_tr:]]


def outside(values, tol=TOL):
    """Máscara de valores fuera de [0,1] (escala MinMax sin recorte)."""
    return (values < -tol) | (values > 1 + tol)


def excursion(values):
    """Máxima salida de [0,1], o 0 si no hay extrapolación."""
    return float(max(np.max(np.maximum(-values, 0.0)),
                     np.max(np.maximum(values - 1.0, 0.0)), 0.0))


def reproduce(X, types, scenario, seed):
    """Repite el preprocesamiento de la Task 8 y devuelve ``RepStats``.

    Escalado sobre las tuplas COMPLETAS de train, antes de amputar; máscaras
    train/test con generadores derivados de semillas distintas. No se ajusta
    ningún imputador: aquí sólo se caracteriza la partición.
    """
    X_tr_full, X_te_full = partition(X, seed)
    scaler = SafeMinMaxScaler()
    X_tr = scaler.fit_transform(X_tr_full)
    X_te = scaler.transform(X_te_full)
    _, mask_tr = missingness.ampute(X_tr, scenario["mechanism"],
                                    scenario["missing_rate"], seed, types)
    _, mask_te = missingness.ampute(X_te, scenario["mechanism"],
                                    scenario["missing_rate"],
                                    seed + 12345, types)
    deg_cols = np.isclose(scaler.data_range_, 0.0)
    degenerate = tuple(types.names[j] for j in np.flatnonzero(deg_cols))
    values = X_te[mask_te]
    return RepStats(
        rep=0, seed=seed,
        n_train=X_tr.shape[0], n_test=X_te.shape[0],
        degenerate=degenerate,
        test_outside=int(outside(X_te).sum()),
        degenerate_outside=int(outside(X_te[:, deg_cols]).sum()) if deg_cols.any() else 0,
        test_max_excursion=excursion(X_te),
        test_rate_by_col=mask_te.mean(axis=0),
        train_rate_by_col=mask_tr.mean(axis=0),
        amputed_cells=int(mask_te.sum()),
        amputed_outside=int(outside(values).sum()),
        amputed_std=float(np.std(values)),
        amputed_max_abs=float(np.max(np.abs(values))),
    )


def diagnose(X, types, scenario, n_repeats):
    """Caracteriza las ``n_repeats`` particiones; la 3ª es la atípica."""
    stats = [reproduce(X, types, scenario, seed) for seed in rep_seeds(n_repeats)]
    for rep, st in enumerate(stats, start=1):
        st.rep = rep
    return stats


def top_columns(stats, names, limit=5):
    """Columnas con mayor desviación de tasa de amputación en la rep 3."""
    atypical = stats[ATYPICAL_REP - 1]
    others = np.array([st.test_rate_by_col for st in stats
                       if st.rep != ATYPICAL_REP])
    median = np.median(others, axis=0)
    spread = np.std(others, axis=0)
    diff = atypical.test_rate_by_col - median
    order = np.argsort(-np.abs(diff))[:limit]
    return [(names[j], float(atypical.test_rate_by_col[j]), float(median[j]),
             float(diff[j]), float(diff[j] / spread[j]) if spread[j] > 0 else math.nan)
            for j in order]


def fmt(value, digits=6):
    """Número legible; ``—`` para NaN/None (nunca un 0 silencioso)."""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:.{digits}g}" if math.isfinite(number) else "—"


def finite(values):
    """Valores finitos de una serie con NaN/None (métricas no medidas)."""
    out = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out.append(number)
    return out


def read_sources(args):
    """Checkpoints LEÍDOS (nunca escritos): línea base y corrida ``results_v2``."""
    sources = []
    if os.path.isfile(args.baseline):
        meta, reps = export_results.read_checkpoint(args.baseline)
        sources.append(("Línea base archivada (5 reps, `MCAR_20`, checkpoint "
                        "anterior a `revision02-v3`)", reps))
        if args.scenario != SCENARIO_ID:
            print(f"[AVISO] la línea base es {SCENARIO_ID}; el escenario "
                  f"{args.scenario} no es comparable con sus métricas")
    else:
        print(f"[AVISO] no se encontró {args.baseline}")
    path = os.path.join(args.input, args.scenario,
                        export_results.CHECKPOINT_NAME)
    if os.path.isfile(path):
        meta, reps = export_results.read_checkpoint(path)
        export_results.validate_meta(meta, args.scenario, path)
        sources.append((f"Corrida de la revisión 02 (`{path}`, "
                        f"`{experiment_config.RESULTS_SCHEMA}`)", reps))
    else:
        print(f"[AVISO] {path} no existe todavía: las métricas por método "
              "de la corrida nueva quedan PENDIENTES de la máquina destino")
    return sources


def method_rows(label, reps):
    """Tabla larga método × métrica: rep 3, mediana de las demás, cociente."""
    rec = next((r for r in reps if r.get("rep_seed") == ATYPICAL_SEED), None)
    if rec is None:
        return [f"**PENDIENTE**: `{label}` no contiene la repetición 3 "
                f"(semilla `{ATYPICAL_SEED}`).", ""]
    results = rec.get("results") or {}
    metrics = [m for m in (*RESULT_METRICS, "mse", "mae", "r2")
               if any(m in (results.get(method) or {}) for method in results)]
    metrics = list(dict.fromkeys(metrics))
    if not metrics:
        return ["**PENDIENTE**: la repetición 3 no trae métricas por método.", ""]
    rows = ["| método | métrica | rep 3 | mediana otras reps | cociente |",
            "|---|---|---:|---:|---:|"]
    others = [r.get("results") or {} for r in reps if r.get("rep") != rec.get("rep")]
    for method in sorted(results):
        for metric in metrics:
            value = (results.get(method) or {}).get(metric)
            baseline = finite([(o.get(method) or {}).get(metric) for o in others])
            med = float(np.median(baseline)) if baseline else math.nan
            number = finite([value])
            ratio = (number[0] / med
                     if number and math.isfinite(med) and med != 0 else math.nan)
            rows.append(f"| `{method}` | `{metric}` | {fmt(number[0] if number else None)} "
                        f"| {fmt(med)} | {fmt(ratio)} |")
    return rows


def render_findings(args, stats, types, sources, smoke=False):
    """Bloque generado del informe (determinista, sin conclusiones inventadas)."""
    scenario = experiment_config.get_scenario(args.scenario)
    atypical = stats[ATYPICAL_REP - 1]
    seeds = [st.seed for st in stats]
    lines = [
        "> Bloque generado por `diagnose_partition3.py`. Se sustituye en cada "
        "corrida; las secciones fuera de los marcadores (decisión `C46`, campos "
        "a rellenar) se conservan.",
        "",
        "### D1. Reproducción de la partición",
        "",
        f"- Modo: **{'SMOKE sintético (verificación local)' if smoke else 'máquina destino'}**; "
        f"dataset: `{'(sintético 200x6)' if smoke else args.dataset}`.",
        f"- Escenario `{args.scenario}`: mechanism=`{scenario['mechanism']}`, "
        f"missing_rate=`{scenario['missing_rate']}`, test_size=`{TEST_SIZE}`. "
        + ("Muestra sintética de 200 filas, sin estratificar."
           if smoke else f"Muestra estratificada de `{SAMPLE_SIZE}` filas "
                        "(estrato `N3_*`), igual que `main()`."),
        f"- Semilla exacta de la repetición {ATYPICAL_REP}: **`{ATYPICAL_SEED}`**; "
        f"semillas comparadas: `{', '.join(str(s) for s in seeds[:5])}`"
        f"{'…' if len(seeds) > 5 else ''} "
        f"({len(seeds)} reps, `default_rng({SEED})`).",
        f"- Split reproducido con `default_rng({ATYPICAL_SEED})`: "
        f"train={atypical.n_train}, test={atypical.n_test}, "
        f"columnas={len(types.names)} "
        f"({sum(k == 'numeric' for k in types.kinds)} numéricas, "
        f"{sum(k == 'dummy' for k in types.kinds)} dummies).",
        "- Protocolo: `SafeMinMaxScaler` ajustado sobre las tuplas completas de "
        "train, escalado ANTES de amputar (Task 8) y `missingness.ampute` con "
        "`seed` en train y `seed + 12345` en test. No se ajustó ningún imputador.",
        "",
        "### D2. Distribución de celdas amputadas: rep 3 frente a las demás",
        "",
        "| rep | semilla | celdas amputadas (test) | desviación máx. tasa por "
        "columna | valores amputados fuera de [0,1] | std valores | máx. valor absoluto |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for st in stats:
        dev = float(np.max(np.abs(st.test_rate_by_col - st.test_rate_by_col.mean())))
        lines.append(f"| {st.rep}{' **(atípica)**' if st.rep == ATYPICAL_REP else ''} "
                     f"| `{st.seed}` | {st.amputed_cells} | {fmt(dev)} "
                     f"| {st.amputed_outside} | {fmt(st.amputed_std)} "
                     f"| {fmt(st.amputed_max_abs)} |")
    lines += [
        "",
        "Columnas con mayor diferencia entre la tasa de amputación de la rep 3 "
        "y la mediana de las demás (`z` = diferencia / desviación de las demás):",
        "",
        "| columna | tasa rep 3 | mediana otras | diferencia | z |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, rate, median, diff, z in top_columns(stats, types.names):
        lines.append(f"| `{name}` | {fmt(rate)} | {fmt(median)} | {fmt(diff)} | {fmt(z)} |")
    max_dev_rep3 = float(np.max(np.abs(
        atypical.test_rate_by_col - atypical.test_rate_by_col.mean())))
    max_dev_others = max(float(np.max(np.abs(
        st.test_rate_by_col - st.test_rate_by_col.mean())))
        for st in stats if st.rep != ATYPICAL_REP)
    train_dev = float(np.max(np.abs(
        atypical.train_rate_by_col - atypical.train_rate_by_col.mean())))
    lines += [
        "",
        f"Desviación máxima de la tasa por columna: rep 3 = {fmt(max_dev_rep3)}, "
        f"máximo de las demás = {fmt(max_dev_others)}. En train de la rep 3 es "
        f"{fmt(train_dev)}; la máxima diferencia de tasa train/test por "
        f"columna es "
        f"{fmt(float(np.max(np.abs(atypical.test_rate_by_col - atypical.train_rate_by_col))))}. "
        "Una diferencia grande señalaría variables amputadas de forma "
        "desigual en la partición; interpretarla requiere las métricas de la "
        "corrida remota.",
        "",
        "### D3. Extrapolación y columnas de rango degenerado (`C43`)",
        "",
        f"- Columnas de rango degenerado en train (rep 3): "
        f"{len(atypical.degenerate)} "
        f"(`{', '.join(atypical.degenerate[:8]) or 'ninguna'}`).",
        f"- Celdas de test fuera de [0,1] en esas columnas: "
        f"**{sum(st.degenerate_outside for st in stats)}** en las "
        f"{len(stats)} repeticiones (`SafeMinMaxScaler` las fuerza a 0).",
        f"- Celdas de test fuera de [0,1] en TOTAL (rep 3): "
        f"{atypical.test_outside}; máxima salida = "
        f"{fmt(atypical.test_max_excursion)}; celdas amputadas fuera de [0,1] "
        f"= {atypical.amputed_outside}.",
        "- `SafeMinMaxScaler` elimina la extrapolación en columnas constantes "
        "en train; junto con el escalado ANTES de amputar de la Task 8 evita "
        "además el doble escalado/ajuste sobre valores amputados. "
        "`MinMaxScaler` NO recorta las columnas no degeneradas: los valores "
        "de test que exceden el rango de train siguen pudiendo dar errores "
        "MSE grandes con MAE normal. Si ésa es la causa del comportamiento "
        "de la rep 3 se decide con las métricas por método de la corrida "
        "remota y con la revisora (`C43`, `C46`); aquí no se adelanta ninguna "
        "conclusión.",
        "",
        "### D4. Métricas por método (sólo datos REALES ya disponibles)",
        "",
    ]
    if not sources:
        lines += ["**PENDIENTE**: sin checkpoints en modo `--smoke` (no se "
                  "fabrican métricas). En la máquina destino se vuelcan aquí "
                  "las de la línea base archivada y las de `results_v2`.", ""]
    for label, reps in sources:
        lines += [f"#### {label}", ""]
        lines += method_rows(label, reps)
        lines.append("")
    lines += [
        "### D5. Cierre con la revisora (campos `PENDIENTE`)",
        "",
        "- Completar la decisión `C46` (sección 5 del informe) con la revisora "
        "tras ver estos datos; rellenar los campos marcados `PENDIENTE`.",
        "- Confirmar si la corrección de escalado de la Task 8 elimina el "
        "comportamiento atípico comparando la rep 3 de la corrida nueva con "
        "la de la línea base.",
    ]
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Diagnóstico de la repetición atípica 3 (C43/C46).")
    parser.add_argument("--smoke", action="store_true",
                        help="datos sintéticos 200x6: sin dataset real, GPU, "
                             "resultados ni escritura del informe")
    parser.add_argument("--paper", default=os.environ.get(
        "PAPER", os.path.join(ROOT, "..", "revision-02-resolucion")),
        help="raíz del repo del paper (por defecto %(default)s)")
    parser.add_argument("--report", default=None,
                        help="informe a actualizar (por defecto "
                             "<paper>/docs/analisis_particion_atipica.md)")
    parser.add_argument("--dataset", default=os.path.join(ROOT, "datasets",
                                                          "df_encoded.csv"),
                        help="dataset completo (por defecto %(default)s)")
    parser.add_argument("--input", default="results_v2",
                        help="raíz de checkpoints de la corrida nueva "
                             "(por defecto %(default)s)")
    parser.add_argument("--baseline", default=os.path.join(
        ROOT, "imputation_experiment_optuna_v2_baseline",
        "checkpoint_repetitions.jsonl"),
        help="checkpoint archivado de 5 reps (por defecto %(default)s)")
    parser.add_argument("--scenario", default=SCENARIO_ID,
                        choices=list(experiment_config.SCENARIOS_BY_ID),
                        help="escenario de la línea base (por defecto %(default)s)")
    parser.add_argument("--n-repeats", type=int, default=N_REPEATS,
                        help=f"repeticiones a comparar (por defecto {N_REPEATS})")
    args = parser.parse_args(argv)
    if args.n_repeats < ATYPICAL_REP:
        parser.error(f"--n-repeats debe ser >= {ATYPICAL_REP}")
    if args.report is None:
        args.report = os.path.join(args.paper, "docs",
                                   "analisis_particion_atipica.md")
    return args


def update_report(path, findings):
    """Sustituye SÓLO el bloque entre marcadores; conserva la decisión `C46`."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if BEGIN_MARK not in text or END_MARK not in text:
        raise ValueError(f"{path} no tiene los marcadores {BEGIN_MARK} / "
                         f"{END_MARK}: no se reescribe el informe")
    head, rest = text.split(BEGIN_MARK, 1)
    _, tail = rest.split(END_MARK, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + BEGIN_MARK + "\n" + findings.rstrip() + "\n"
                + END_MARK + tail)
    return path


def main(argv=None):
    args = parse_args(argv)
    scenario = experiment_config.get_scenario(args.scenario)
    if args.smoke:
        X, types = synthetic_data()
        sources = []
        smoke = True
    else:
        if not os.path.isfile(args.dataset):
            print(f"FALLO: no se encontró {args.dataset}; cópialo según "
                  "GUIA_EJECUCION_REVISION02.md y comprueba su sha256sum",
                  file=sys.stderr)
            return 1
        try:
            X, types = load_data(args.dataset)
            sources = read_sources(args)
        except (OSError, ValueError) as exc:
            print(f"FALLO al leer los datos/checkpoints: {exc}", file=sys.stderr)
            return 1
        smoke = False
    stats = diagnose(X, types, scenario, args.n_repeats)
    findings = render_findings(args, stats, types, sources, smoke=smoke)
    atypical = stats[ATYPICAL_REP - 1]
    print(f"[DIAGNÓSTICO] rep {ATYPICAL_REP} seed={atypical.seed}: "
          f"train={atypical.n_train} test={atypical.n_test} "
          f"celdas amputadas={atypical.amputed_cells} "
          f"columnas degeneradas={len(atypical.degenerate)} "
          f"fuera de [0,1] (degeneradas)={atypical.degenerate_outside}")
    if args.smoke:
        print("[SMOKE] OK: diagnóstico sintético sin dataset real, GPU, "
              "resultados ni artefactos; informe intacto")
        return 0
    try:
        update_report(args.report, findings)
    except (OSError, ValueError) as exc:
        print(f"FALLO al actualizar el informe: {exc}", file=sys.stderr)
        return 1
    print(f"[DIAGNÓSTICO] actualizado {args.report} "
          f"({len(sources)} fuente(s) de métricas por método)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
