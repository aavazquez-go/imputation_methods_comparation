#!/usr/bin/env python3
"""Exporta los checkpoints por escenario a un CSV largo (máquina destino).

Uso en la máquina destino (la guía da la ruta absoluta al repo del paper)::

    .venv/bin/python export_results.py --input results_v2 \
        --output /ruta/al/repo-del-paper/docs/imputation_results_v2.csv

Entrada: ``<input>/<id>/checkpoint_repetitions.jsonl`` (la ruta que produce
``experiment_state.checkpoint_path``), con una línea de ``meta`` y una por
repetición. Salida, esquema exacto del plan de la revisión 02::

    mechanism, rate, method, repetition, mae, error_rate, mse,
    runtime_s, energy_kwh, seed

Reglas de datos (handoffs de la revisión):

* ``RESULTS_SCHEMA`` vigente = ``revision02-v3``: se valida en el ``meta``.
* ``mae`` <- ``mae_continuous`` y ``error_rate`` <- ``error_rate_categorical``
  de ``RESULT_METRICS``; el paper reporta MAE sobre continuas y tasa de error
  sobre dummies, con ``mse`` como diagnóstico complementario.
* NaN/``null`` POR DISEÑO (``SME_20`` no amputa dummies) se exporta como celda
  vacía con ``na_rep=''``: NUNCA como 0. Lo mismo para ``energy_kwh`` cuando
  codecarbon no tiene NVML (degradación de ``analysis.measure_energy``).
* ``runtime_s``/``energy_kwh`` vienen de ``efficiency[metodo]`` del registro
  (Task 10, ``analysis.measure_energy`` por método y repetición). Si el
  checkpoint es anterior a ese cableado, ``runtime_s`` se deriva de
  ``fit_time + impute_time`` (Task 8) y ``energy_kwh`` queda vacío.
* JSON estricto: ``experiment_state.Checkpoint`` ya normaliza NaN a ``null``,
  pero un checkpoint antiguo pudo escribir el literal ``NaN`` (``allow_nan``
  por defecto de ``json.dumps``). ``parse_constant`` lo tolera y lo convierte
  en ``None`` en lugar de admitirlo como float NaN silencioso.
* Sólo se exportan los directorios cuyo id está en ``SCENARIOS_BY_ID``; los
  ajenos (``<id>.old`` de un piloto/archivado) se omiten con ``[AVISO]`` para
  no abortar la exportación por un ``Escenario desconocido``.
* NUNCA se escribe un CSV parcial en silencio: ``export`` falla con 0 registros
  y, salvo ``--allow-partial`` (fixtures sintéticos), si faltan escenarios de
  los 13 de ``SCENARIOS_BY_ID``. ``main`` devuelve exit 1 en ambos casos.

Sólo LEE los checkpoints y ESCRIBE el CSV indicado en ``--output``.
"""

import argparse
import json
import math
import os
import sys

import pandas as pd

from experiment_config import RESULTS_SCHEMA, SCENARIOS_BY_ID

OUTPUT_COLUMNS = (
    "mechanism", "rate", "method", "repetition", "mae", "error_rate", "mse",
    "runtime_s", "energy_kwh", "seed",
)
CHECKPOINT_NAME = "checkpoint_repetitions.jsonl"
# Métrica del esquema de RESULT_METRICS que alimenta cada columna de salida.
METRIC_SOURCES = {
    "mae": "mae_continuous",
    "error_rate": "error_rate_categorical",
    "mse": "mse",
}


def _number(value):
    """float o NaN explícito («no medido»), jamás 0 por defecto."""
    if value is None:
        return float("nan")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def _loads(line):
    """``json.loads`` tolerando el literal ``NaN`` de checkpoints antiguos."""
    return json.loads(line, parse_constant=lambda _value: None)


def read_checkpoint(path):
    """Devuelve ``(meta, reps)``; ignora líneas truncadas/no objeto."""
    meta, reps = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = _loads(line)
            except (ValueError, TypeError):
                continue
            if not isinstance(record, dict):
                continue
            if meta is None and "random_state" in record:
                meta = record
            elif "rep" in record:
                reps.append(record)
    reps.sort(key=lambda record: _number(record.get("rep")))
    return meta, reps


def validate_meta(meta, scenario_id, path):
    """Esquema vigente y congruencia con ``SCENARIOS_BY_ID`` (Task 10)."""
    expected = SCENARIOS_BY_ID.get(scenario_id)
    if expected is None:
        raise ValueError(
            f"Escenario desconocido {scenario_id!r} en {path}: "
            f"válidos {', '.join(SCENARIOS_BY_ID)}"
        )
    if meta is None:
        print(f"[AVISO] {path} sin línea de meta: se usa la configuración de "
              f"{scenario_id}")
    else:
        schema = meta.get("results_schema")
        if schema != RESULTS_SCHEMA:
            raise ValueError(
                f"El checkpoint {path} pertenece a otro esquema de resultados: "
                f"se esperaba results_schema={RESULTS_SCHEMA!r} y se encontró "
                f"{schema!r}. No se exporta: usa un checkpoint por escenario."
            )
        for key, config_key in (("mechanism", "mechanism"),
                                ("missing_rate", "missing_rate")):
            if key in meta and meta[key] != expected[config_key]:
                raise ValueError(
                    f"meta incongruente en {path}: {key}={meta[key]!r} frente a "
                    f"{scenario_id} ({expected[config_key]!r})"
                )
    return expected


def build_rows(input_root):
    """Filas del CSV largo desde ``<input_root>/<id>/checkpoint_repetitions.jsonl``.

    Sólo se exportan los ids de ``SCENARIOS_BY_ID``: un directorio ajeno
    (p. ej. el ``<id>.old`` de un piloto o de un cambio de configuración) se
    omite CON aviso, para que archivar un checkpoint viejo no aborte la
    exportación final. La guía pide moverlo fuera de ``results_v2/``; ésta es
    la red de seguridad.
    """
    rows = []
    for scenario_id in sorted(os.listdir(input_root)):
        path = os.path.join(input_root, scenario_id, CHECKPOINT_NAME)
        if not os.path.isfile(path):
            continue
        if scenario_id not in SCENARIOS_BY_ID:
            print(f"[AVISO] se omite {path}: {scenario_id!r} no está en "
                  "SCENARIOS_BY_ID (piloto/copia .old); muévelo fuera de "
                  "results_v2/ para no dejar basura")
            continue
        meta, reps = read_checkpoint(path)
        scenario = validate_meta(meta, scenario_id, path)
        for record in reps:
            results = record.get("results") or {}
            efficiency = record.get("efficiency") or {}
            for method in sorted(results):
                metrics = results[method] or {}
                values = efficiency.get(method) or {}
                runtime_s = _number(values.get("runtime_s"))
                if math.isnan(runtime_s) and "runtime_s" not in values:
                    fit, impute = (_number(metrics.get("fit_time")),
                                   _number(metrics.get("impute_time")))
                    if not (math.isnan(fit) or math.isnan(impute)):
                        runtime_s = fit + impute
                row = {
                    "mechanism": scenario["mechanism"],
                    "rate": scenario["missing_rate"],
                    "method": method,
                    "repetition": int(_number(record.get("rep"))),
                    "seed": int(_number(record.get("rep_seed"))),
                    "runtime_s": runtime_s,
                    "energy_kwh": _number(values.get("energy_kwh")),
                }
                for column, source in METRIC_SOURCES.items():
                    row[column] = _number(metrics.get(source))
                rows.append(row)
    return rows


def escenarios_faltantes(df):
    """Escenarios ``(mechanism, rate)`` de los 13 que no aparecen en ``df``."""
    esperados = {(s["mechanism"], s["missing_rate"])
                 for s in SCENARIOS_BY_ID.values()}
    if df.empty:
        return esperados
    obtenidos = set(zip(df["mechanism"], df["rate"].astype(float)))
    return esperados - obtenidos


def export(input_root, output_path, require_all=False):
    """Escribe el CSV con el esquema fijo; devuelve el DataFrame.

    Con ``require_all`` (lo activa ``main`` salvo ``--allow-partial``) se exigen
    registros y los 13 escenarios ANTES de escribir: un escenario perdido por un
    fallo silencioso de ``main()`` no puede producir un CSV de esquema correcto
    con exit 0.
    """
    df = pd.DataFrame(build_rows(input_root), columns=OUTPUT_COLUMNS)
    df = df.sort_values(["mechanism", "rate", "method", "repetition"],
                        kind="stable").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"0 registros en {input_root}: no se escribe {output_path} "
                         "(revisa los checkpoints de results_v2/)")
    faltantes = escenarios_faltantes(df)
    if faltantes and require_all:
        raise ValueError(f"faltan {len(faltantes)} de 13 escenarios en {input_root}: "
                         f"{sorted(faltantes)}; no se escribe {output_path} "
                         "(usa --allow-partial sólo con fixtures sintéticos)")
    parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent, exist_ok=True)
    # na_rep='' => NaN/null por diseño (SME_20, codecarbon sin NVML) queda como
    # celda vacía, NUNCA como 0 silencioso.
    df.to_csv(output_path, index=False, na_rep="")
    print(f"Exportados {len(df)} registros de {input_root} a {output_path} "
          f"(results_schema={RESULTS_SCHEMA})")
    return df


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="results_v2",
                        help="raíz con los checkpoints por escenario "
                             "(por defecto %(default)s)")
    parser.add_argument("--output", default="docs/imputation_results_v2.csv",
                        help="CSV de salida; en la máquina destino, la ruta al "
                             "repo del paper (por defecto %(default)s)")
    parser.add_argument("--allow-partial", action="store_true",
                        help="permite menos de 13 escenarios (sólo fixtures "
                             "sintéticos; nunca en la corrida real)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not os.path.isdir(args.input):
        print(f"FALLO: no existe el directorio de entrada {args.input}", file=sys.stderr)
        return 1
    try:
        export(args.input, args.output, require_all=not args.allow_partial)
    except (ValueError, OSError) as exc:
        print(f"FALLO: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
