# Importar librerías necesarias
import os
import re
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')
from fancyimpute import SoftImpute
from clases import ImputationExperiment, TUNE_METHODS, stratified_sample_indices

import tensorflow as tf


# NVIDIA CUDA Compatibility: suelo de driver por versión menor de CUDA
# (CUDA 12.5 GA -> >= 555.42.02; CUDA 13.x -> >= 580).
_MIN_DRIVER_CUDA = (((12, 5), (555, 42, 2)), ((13, 0), (580, 0, 0)))


def _parse_version(texto):
    """``'12.5.1'``/``'550.163.01'`` -> tupla de enteros; None si no se parsea."""
    m = re.search(r'(\d+)\.(\d+)(?:\.(\d+))?', texto or '')
    return tuple(int(p or 0) for p in m.groups()) if m else None


def _driver_cuda_info():
    """(CUDA máxima del driver, versión del driver) de la cabecera nvidia-smi."""
    try:
        out = subprocess.run(['nvidia-smi'], capture_output=True, text=True,
                             timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None, None
    texto = getattr(out, 'stdout', None) or ''
    texto = texto.decode('utf-8', 'replace') if isinstance(texto, bytes) else str(texto)
    cuda = re.search(r'CUDA Version:\s*(\d+\.\d+)', texto)
    driver = re.search(r'Driver Version:\s*(\d+\.\d+(?:\.\d+)?)', texto)
    return (_parse_version(cuda.group(1)) if cuda else None,
            _parse_version(driver.group(1)) if driver else None)


def _driver_insuficiente(tf_module):
    """Comparación ESTÁTICA: sin ejecutar ninguna op de TensorFlow.

    ``tf.sysconfig.get_build_info()['cuda_version']`` es el CUDA del runtime de
    TF; ``CUDA Version`` de nvidia-smi es el máximo que soporta el driver. Con
    driver 550 (12.4) y TF cu12.5 (12.5) el driver es insuficiente. Si no se
    puede determinar (sin nvidia-smi o versión no parseable) devuelve False:
    no ocultar antes que degradar en falso.
    """
    try:
        tf_cuda = _parse_version(
            tf_module.sysconfig.get_build_info().get('cuda_version'))
    except (AttributeError, TypeError, ValueError):
        return False
    if tf_cuda is None:
        return False
    driver_cuda, driver_version = _driver_cuda_info()
    if driver_cuda is None:
        return False
    if driver_cuda[:2] < tf_cuda[:2]:
        return True
    for desde, minimo in _MIN_DRIVER_CUDA:
        if tf_cuda[:2] >= desde and driver_version is not None \
                and driver_version < minimo:
            return True
    return False


def configure_tf_gpu(tf_module=None):
    """Oculta la GPU si el driver es insuficiente, ANTES de cualquier op de TF.

    Un sondeo eager (`tf.zeros` en /GPU:0) inicializaría el contexto de TF 2.21
    y haría fallar tanto `set_visible_devices` como `set_memory_growth` con
    «cannot be modified after being initialized». Por eso la compatibilidad se
    decide de forma ESTÁTICA (build info de TF + cabecera de nvidia-smi), sin
    operaciones: así el ocultado y el memory growth siempre llegan a tiempo.
    Es configuración de importación: no afecta a --dry-run ni a --smoke.
    """
    tf_module = tf_module if tf_module is not None else tf
    gpus = tf_module.config.list_physical_devices('GPU')
    if not gpus:
        return []
    if not _driver_insuficiente(tf_module):
        return gpus
    try:
        tf_module.config.set_visible_devices([], 'GPU')
    except RuntimeError as exc:
        print(f'[AVISO] driver insuficiente: no se pudo ocultar la GPU ({exc}); '
              'la GPU SIGUE VISIBLE y la degradación a CPU NO está garantizada')
        return gpus
    print('[AVISO] driver insuficiente; GAIN en CPU (GPU ocultada antes de '
          'inicializar TensorFlow)')
    return []


gpus = configure_tf_gpu()
if gpus:
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    print("[INFO]", gpus)
else:
    print("[AVISO] No hay GPU visible; el script puede continuar con TensorFlow en CPU.")
import experiment_config
import experiment_state
import missingness
from experiment_config import (
    INNER_CV_SPLITS, N_REPEATS, N_TRIALS_OPTUNA, RESULT_METRICS, SEED, TEST_SIZE,
)

# Configuración de estilo visual
plt.style.use('default')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

# Colores del tema editorial
COLORS = {
    'primary': '#2C5530',      # Verde bosque profundo
    'secondary': '#F5F5DC',    # Beige suave
    'accent': '#8B4513',       # Marrón tierra
    'light_green': '#90EE90',  # Verde claro
    'warm_brown': '#D2B48C'    # Marrón cálido
}

print("✓ Todas las librerías importadas correctamente")


def run_smoke():
    """Una repetición sintética 200x6: sin dataset real, GPU, lock ni checkpoint."""
    print("[SMOKE] 1 repetición sobre datos sintéticos 200x6 "
          "(sin dataset real, GPU, lock ni checkpoint)")
    X = np.random.default_rng(SEED).normal(size=(200, 6))
    experiment = ImputationExperiment(n_folds=INNER_CV_SPLITS, random_state=SEED)
    experiment.imputation_methods = {"mean": SimpleImputer(strategy="mean")}
    results_repeated = experiment.run_experiment_repeated_holdout(
        X=X,
        y=None,
        missing_rate=experiment_config.MISSING_RATES[0],
        test_size=TEST_SIZE,
        n_repeats=1,
        inner_cv_splits=INNER_CV_SPLITS,
        n_trials_optuna=N_TRIALS_OPTUNA,
        tune_methods=[],
        metric='mse',
        random_state=SEED,
        checkpoint=None,
        resume=False,
    )
    report = experiment.generate_repeated_holdout_report()
    print("[SMOKE] OK: 1 repetición completada sin escribir resultados.")
    return experiment, results_repeated, report


def build_meta(scenario, n_repeats, tune_methods=None):
    """Meta del checkpoint; el escenario SME expone además su regla de ausencia."""
    if tune_methods is None:
        tune_methods = list(TUNE_METHODS)
    meta = {
        'random_state': SEED,
        'n_repeats': n_repeats,
        'n_trials_optuna': N_TRIALS_OPTUNA,
        'mechanism': scenario['mechanism'],
        'missing_rate': scenario['missing_rate'],
        'test_size': TEST_SIZE,
        'inner_cv_splits': INNER_CV_SPLITS,
        'tune_methods': tune_methods,
        'results_schema': experiment_config.RESULTS_SCHEMA,
        'code_version': experiment_config.CODE_VERSION,
    }
    if scenario['mechanism'] == experiment_config.SME_MECHANISM:
        meta['sme_rule'] = missingness.SME_RULE
    return meta


def main(args=None):
    """
    Ejemplo de uso del nuevo esquema: Hold-out 70/30 repetido + Inner 5-CV + Optuna.

    NO modifica el experimento original. Usa la nueva funcionalidad añadida a ImputationExperiment.
    """
    args = args if args is not None else experiment_config.parse_args([])
    if args.dry_run:
        experiment_config.print_scenarios()
        return None, None, None
    if args.smoke:
        return run_smoke()

    scenario = experiment_config.get_scenario(args.scenario)
    mechanism = scenario['mechanism']
    missing_rate = scenario['missing_rate']
    n_repeats = args.n_repeats
    print("Experimento 02: Hold-out 70/30 repetido (OLA_CONFIG fijo; "
          "Optuna desactivado por presupuesto)")
    print("=" * 80)
    print(f"Escenario {scenario['id']}: mechanism={mechanism}, "
          f"missing_rate={missing_rate}, n_repeats={n_repeats}, "
          f"results_schema={experiment_config.RESULTS_SCHEMA}, "
          f"code_version={experiment_config.CODE_VERSION}")

    # Ruling del presupuesto (Task 10): OLA_CONFIG fijo, NUNCA Optuna por
    # repetición. `TUNE_METHODS` sigue existiendo para tunar una sola vez por
    # (mecanismo, tasa, método) si se decide en la máquina destino; el `meta`
    # del checkpoint declara la lista vacía para que `validate_meta` no mezcle
    # configuraciones. Alternativa descartada: 20 trials × 5 folds × 30 reps.
    tune_methods_list = []
    if mechanism == experiment_config.SME_MECHANISM:
        print(f"Regla SME: {missingness.SME_RULE['score']}")
        print(f"Covariantes SME: {missingness.SME_RULE['covariates']}")

    ok, info = experiment_state.acquire_experiment_lock()
    if not ok:
        print(f"Ya hay un experimento ejecutándose ({info}).")
        raise SystemExit(1)
    experiment_state.install_lock_cleanup()

    meta = build_meta(scenario, n_repeats, tune_methods_list)
    cp = experiment_state.Checkpoint(experiment_state.checkpoint_path(scenario['id']))
    cp.validate_meta(meta)
    completed = cp.load().reps if args.resume else {}
    if completed:
        pending = [i for i in range(1, n_repeats + 1) if i not in completed]
        if pending:
            print(f"Reanudando desde la repetición {pending[0]}")

    # Cargar el dataset: la ruta portátil es `datasets/df_encoded.csv` (la guía
    # pide copiarlo ahí y verificar su sha256sum); el resto son alternativas.
    df_paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'df_encoded.csv'),
        'df_encoded.csv',
        '/home/angel/Workspace/datasets/df_encoded.csv',
        '/media/datos/WORKSPACE/DOCTORADO/phd_code/notebooks/experiments/df_encoded.csv',
    ]
    df_path = next((p for p in df_paths if os.path.exists(p)), df_paths[0])
    if not os.path.exists(df_path):
        print(f"[AVISO] No se encontró {df_path}; cópialo según "
              "GUIA_EJECUCION_REVISION02.md y comprueba su sha256sum")
    print(f"Dataset: {df_path}")
    df = pd.read_csv(df_path)
    print(f"Columnas del dataframe: {df.columns}")

    # Conservar nombres/tipos (33 numéricas N*/F* + 24 dummies) en lugar de
    # perderlos con df.values: `ampute` y Task 8 los necesitan.
    feature_types = missingness.FeatureTypes.from_columns(df.columns)
    print(f"Tipos de columna: {sum(k == 'numeric' for k in feature_types.kinds)} "
          f"numéricas, {sum(k == 'dummy' for k in feature_types.kinds)} dummies")
    X = df.values
    mask = ~np.isnan(X).any(axis=1)
    X_complete = X[mask]
    # Ruling del presupuesto: muestra ESTRATIFICADA de 50 000 (sector N3_*),
    # determinista; `stratified_sample_indices` degrada con aviso en --smoke/tests.
    sample_idx = stratified_sample_indices(X_complete, feature_types,
                                           size=50000, seed=SEED)
    X = X_complete[sample_idx]
    print(f"Dataset: {X.shape[0]} muestras, {X.shape[1]} features")
    
    # Inicializar experimento
    experiment = ImputationExperiment(n_folds=5, random_state=SEED)

    try:
        # Esquema propuesto por coautora: el mecanismo del escenario se aplica
        # en clases.py vía missingness.ampute (máscaras train/test independientes).
        results_repeated = experiment.run_experiment_repeated_holdout(
            X=X,
            y=None,
            missing_rate=missing_rate,
            test_size=TEST_SIZE,     # Hold-out 70/30
            n_repeats=n_repeats,
            inner_cv_splits=INNER_CV_SPLITS,  # 5-CV interno para búsqueda
            n_trials_optuna=N_TRIALS_OPTUNA,
            tune_methods=tune_methods_list,
            metric='mse',
            random_state=SEED,
            checkpoint=cp,
            resume=args.resume,
            mechanism=mechanism,
            feature_types=feature_types,
        )
        
        # Generar reporte
        results_df_rep = experiment.generate_repeated_holdout_report()
        
        # -----------------------------------------------
        # Figuras para toma de decisiones / paper
        # -----------------------------------------------
        plots_dir = 'imputation_experiment_optuna/plots'
        os.makedirs(plots_dir, exist_ok=True)

        # (0) EFICIENCIA (Task 10): runtime_s/energy_kwh medidos por
        # (método, repetición) y guardados en el checkpoint por `clases.py`.
        try:
            import analysis
            eff_rows = []
            for rep_idx, by_method in enumerate(
                    results_repeated.get('efficiency', []), start=1):
                for method, values in by_method.items():
                    eff_rows.append({'method': method, 'repetition': rep_idx,
                                     'runtime_s': values.get('runtime_s'),
                                     'energy_kwh': values.get('energy_kwh')})
            if eff_rows:
                eff_df = pd.DataFrame(eff_rows)
                print(f"[EFICIENCIA] runtime_s total={eff_df.runtime_s.sum():.1f}s, "
                      f"energy_kwh total={eff_df.energy_kwh.sum(min_count=1):.6f} "
                      "(NaN = sin codecarbon/NVML, nunca 0)")
                analysis.letter_value_plot(
                    eff_df, f'{plots_dir}/letter_value_runtime.png')
        except Exception as e:
            print(f"No se pudo generar el Letter-Value plot: {e}")

        # (1) FIGURA PRINCIPAL: boxplot de métricas de TEST por método (repeticiones)
        try:
            experiment.plot_repeated_holdout_boxplot(
                save_path=f'{plots_dir}/boxplot_test_metrics.png')
        except Exception as e:
            print(f"No se pudo generar boxplot: {e}")
        
        # (2) JUSTIFICACIÓN METODOLÓGICA: convergencia por nº de repeticiones
        try:
            experiment.plot_convergence_repetitions(
                metric='mse',
                save_path=f'{plots_dir}/convergence_repetitions_mse.png')
        except Exception as e:
            print(f"No se pudo generar convergencia: {e}")
        
        # (3) DIAGNÓSTICO DE BÚSQUEDA (anexo): historial de Optuna por método tunado
        #     (repetición -1 = última)
        for mname in tune_methods_list:
            try:
                experiment.plot_optuna_history(
                    mname, repeat_idx=-1,
                    save_path=f'{plots_dir}/optuna_history_{mname}.png')
            except Exception as e:
                print(f"No se pudo generar historial Optuna para {mname}: {e}")
        
        # (4) DIAGNÓSTICO INTERNO: importancia de hiperparámetros (no para el paper)
        for mname in tune_methods_list:
            try:
                experiment.plot_optuna_param_importances(
                    mname, repeat_idx=-1,
                    save_path=f'{plots_dir}/optuna_importances_{mname}.png')
            except Exception as e:
                print(f"No se pudieron generar importancias para {mname}: {e}")
        
        # Guardar resultados
        os.makedirs('imputation_experiment_optuna', exist_ok=True)
        results_df_rep.to_csv('imputation_experiment_optuna/results_repeated_holdout.csv', index=False)
        
        # Guardar también por repetición, con el esquema de 7 métricas de la
        # Task 8 (fuente única RESULT_METRICS): lo consume export_results.py
        # en la máquina destino. NaN = métrica sin celdas que medir (SME_20).
        by_rep_dfs = []
        for mname, vals in results_repeated['by_repeat'].items():
            df_m = pd.DataFrame(vals)
            for metric in RESULT_METRICS:
                if metric not in df_m:
                    df_m[metric] = np.nan
            df_m['method'] = mname
            df_m['repeat'] = range(1, len(df_m)+1)
            by_rep_dfs.append(df_m[['method', 'repeat', *RESULT_METRICS]])
        if by_rep_dfs:
            pd.concat(by_rep_dfs, ignore_index=True).to_csv(
                'imputation_experiment_optuna/results_by_repeat.csv',
                index=False
            )
        
        print(f"\n✓ Resultados guardados en: imputation_experiment_optuna/")
        return experiment, results_repeated, results_df_rep
        
    except Exception as e:
        # Un escenario fallido NO puede degradar a (None, None, None) con exit 0:
        # el bucle de la guía (§4) usa `|| break` y el exportador exige 13
        # escenarios, pero la propagación es la primera barrera.
        print(f"Error en la ejecución: {str(e)}")
        import traceback
        traceback.print_exc()
        raise SystemExit(1) from e


if __name__ == "__main__":
    exp, res_rep, df_rep = main(experiment_config.parse_args())
