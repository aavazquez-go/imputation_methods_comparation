"""Configuración por escenarios y CLI del experimento de la revisión 02.

La ejecución real se hace en otra máquina: aquí solo se declaran los escenarios,
se valida la configuración (``--dry-run``) y se comprueba el montaje con datos
sintéticos (``--smoke``).
"""

import argparse

# Parámetros fijos del protocolo (la tasa y el mecanismo vienen del escenario).
SEED = 42
# 30 repeticiones HoldOut 70/30 (main.tex, C46). Es el valor por defecto de la
# CLI; --n-repeats N lo sobreescribe y --pilot lo baja a PILOT_N_REPEATS. Las
# semillas siguen saliendo de default_rng(SEED): las 5 de la línea base
# (89250953, 773956048, 654571518, 438878439, 433015235) son el PREFIJO de 30.
N_REPEATS = 30
N_TRIALS_OPTUNA = 20
TEST_SIZE = 0.3
INNER_CV_SPLITS = 5
PILOT_N_REPEATS = 1

# Versión del esquema de resultados y del código: van en el meta del checkpoint
# para que un checkpoint de otro esquema falle con un mensaje explícito.
# Task 8 amplía el esquema de 3 a 7 métricas => se invalida el de 5 reps.
RESULTS_SCHEMA = "revision02-v3"
CODE_VERSION = "revision02-1"

# Esquema de métricas por repetición (Task 8). Fuente única: la usan
# `_evaluate_final_holdout`, los agregados, el reporte, el boxplot, el CSV por
# repetición y `Checkpoint.append_rep`. Un valor NaN/None significa «sin celdas
# que medir» (p. ej. `error_rate_categorical` en SME_20, donde el mecanismo no
# amputa dummies), NUNCA un 0 silencioso.
RESULT_METRICS = (
    "mse", "mae", "r2", "mae_continuous", "error_rate_categorical",
    "fit_time", "impute_time",
)

MECHANISMS = ("MCAR", "MAR", "MNAR")
MISSING_RATES = (0.2, 0.3, 0.4, 0.5)
SME_MECHANISM = "SME"

SCENARIOS: list[dict] = [
    {"id": f"{mechanism}_{int(rate * 100)}",
     "mechanism": mechanism,
     "missing_rate": rate}
    for mechanism in MECHANISMS
    for rate in MISSING_RATES
] + [
    # El mecanismo informativo PYME se declara aquí; Task 6 implementa `ampute`.
    {"id": "SME_20", "mechanism": SME_MECHANISM, "missing_rate": 0.2},
]

SCENARIOS_BY_ID = {s["id"]: s for s in SCENARIOS}


def get_scenario(scenario_id):
    """Devuelve el escenario por id estable (``MCAR_20``, ..., ``SME_20``)."""
    try:
        return SCENARIOS_BY_ID[scenario_id]
    except KeyError:
        raise ValueError(
            f"Escenario desconocido: {scenario_id}. "
            f"Válidos: {', '.join(SCENARIOS_BY_ID)}"
        ) from None


def validate_scenarios(scenarios=SCENARIOS):
    """Comprueba ids únicos/estables, mecanismos y tasas (MNAR no admite > 50 %)."""
    ids = [s["id"] for s in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("SCENARIOS tiene ids duplicados")
    for s in scenarios:
        mechanism, rate = s["mechanism"], s["missing_rate"]
        if mechanism not in (*MECHANISMS, SME_MECHANISM):
            raise ValueError(f"Mecanismo desconocido en {s['id']}: {mechanism}")
        if not 0 < rate <= 0.5:
            raise ValueError(f"Tasa inválida en {s['id']}: {rate}")
        if s["id"] != f"{mechanism}_{int(rate * 100)}":
            raise ValueError(f"Id de escenario no estable: {s['id']}")
    return scenarios


def print_scenarios():
    """Valida y lista los escenarios; no ejecuta nada ni crea directorios."""
    print(f"Escenarios válidos ({len(validate_scenarios())}):")
    for s in SCENARIOS:
        print(f"  {s['id']:<10} mechanism={s['mechanism']:<4} "
              f"missing_rate={s['missing_rate']}")
    print(f"results_schema={RESULTS_SCHEMA} code_version={CODE_VERSION}")


def parse_args(argv=None):
    """CLI: --scenario --pilot --resume --n-repeats --dry-run --smoke."""
    validate_scenarios()
    parser = argparse.ArgumentParser(
        description="Experimentos de imputación de la revisión 02 (ejecución remota)."
    )
    parser.add_argument(
        "--scenario", choices=list(SCENARIOS_BY_ID), default=SCENARIOS[0]["id"],
        help="id del escenario (por defecto %(default)s)",
    )
    parser.add_argument(
        "--pilot", action="store_true",
        help=f"piloto corto: {PILOT_N_REPEATS} repetición(es) salvo --n-repeats explícito",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="reanuda desde el checkpoint del escenario",
    )
    parser.add_argument(
        "--n-repeats", type=int, default=None,
        help=f"nº de repeticiones (por defecto {N_REPEATS}; con --pilot {PILOT_N_REPEATS})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="valida y lista los escenarios, y sale sin ejecutar nada",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="1 repetición sintética 200x6 sin dataset real, GPU, lock ni checkpoint",
    )
    args = parser.parse_args(argv)
    if args.dry_run and args.smoke:
        parser.error("--dry-run y --smoke son mutuamente excluyentes")
    if args.n_repeats is not None and args.n_repeats < 1:
        parser.error("--n-repeats debe ser >= 1")
    if args.n_repeats is None:
        args.n_repeats = PILOT_N_REPEATS if args.pilot else N_REPEATS
    return args
