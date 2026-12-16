> **HISTÓRICA — NO SEGUIR (revisión 02).** Esta guía está desactualizada:
> dependencias instaladas a mano, números de línea, rutas antiguas y una
> configuración de 5 repeticiones sin `--scenario`/`--resume`/`--dry-run`.
> La guía vigente para la matriz nueva es
> **`../GUIA_EJECUCION_REVISION02.md`** (`GUIA_EJECUCION_REVISION02.md` en la
> raíz de `EXP`, rama `review-02-benchmark`), con
> `docs/presupuesto_computacional.md` y `export_results.py`. Se conserva sólo
> como referencia histórica.

# Ejecución del experimento Optuna en otra máquina (histórica)

Pasos para replicar el experimento de Hold-out 70/30 repetido + Optuna (`imputation_experiment_optuna.py`) en una máquina distinta.

## 1. Archivos que debes copiar

Del proyecto actual, solo necesitas:

```
proyecto/
├── clases.py                       # contiene ImputationExperiment + todo el código nuevo
├── imputation_experiment_optuna.py # script a ejecutar
└── datasets/
    └── df_encoded.csv              # el dataset (~810 MB)
```

El `docs/*.md`, `README.md`, notebook y resultados antiguos son opcionales.

## 2. Crear entorno e instalar dependencias

En la nueva máquina, desde la carpeta del proyecto:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy==2.5.4 pandas==3.0.6 scikit-learn==1.9.1 matplotlib==3.11.2 seaborn==0.13.2 optuna==5.0.0 plotly==7.1.0 kaleido==1.5.0 fancyimpute==0.7.0 tensorflow==2.21.0
```

Son las versiones exactas del `.venv` actual. Notas:

- **TensorFlow** es obligatorio para GAIN; sin él cae a imputación por media (fallback) y los resultados cambian.
- **Plotly + Kaleido** son para los gráficos de Optuna (HTML/PNG); sin ellos el código usa el fallback matplotlib.
- `fancyimpute` se importa en el script aunque no se usa en el flujo Optuna — hay que instalarlo o quitar el `from fancyimpute import SoftImpute` de la línea 16.

## 3. Ajustar la ruta del dataset

En `imputation_experiment_optuna.py`, línea 51:

```python
df_path = '/media/datos/WORKSPACE/DOCTORADO/datasets/df_encoded.csv'
```

Cámbiala por la ruta real de la nueva máquina. El script ya tiene fallbacks (`df_encoded.csv` en el cwd y la ruta antigua), pero mejor poner la correcta directamente.

## 4. Ejecutar

Desde la raíz del proyecto (los CSV y figuras se escriben en rutas relativas):

```bash
cd /ruta/al/proyecto
.venv/bin/python imputation_experiment_optuna.py
```

Salidas:

```
imputation_experiment_optuna/
├── results_repeated_holdout.csv      # medias ± std por método (TEST)
├── results_by_repeat.csv             # resultados por repetición
└── plots/
    ├── boxplot_test_metrics.png
    ├── convergence_repetitions_mse.png
    ├── optuna_history_<método>.html/.png
    └── optuna_importances_<método>.png
```

## 5. Advertencia importante antes de lanzar

El script actual usa **todos los 944.364 registros completos** (el método `run_experiment_repeated_holdout` no tiene el parámetro `complete_sample_frac` del experimento original) y la configuración es 5 repeticiones × 20 trials × 5 folds. Con los tiempos del benchmark (miss_forest ~400 s/fit ya con 20k filas), esto son **días/semanas**, no horas.

Para una primera ejecución razonable en la otra máquina, añade una submuestra justo después de `X = df.values` (línea 71):

```python
rng_sub = np.random.default_rng(42)
mask = ~np.isnan(X).any(axis=1)
X_complete = X[mask]
X = X_complete[rng_sub.choice(len(X_complete), size=50000, replace=False)]
```

Con 50k filas y 5 repeticiones/20 trials el tiempo baja a un rango de horas, y estadísticamente es suficiente (el error estándar sigue siendo despreciable). Después, si la máquina es rápida, sube `n_repeats` a 10–30 y `n_trials_optuna` a 30 en las líneas 87–89.

Para monitorizar en remoto:

```bash
nohup .venv/bin/python imputation_experiment_optuna.py > experimento.log 2>&1 &
tail -f experimento.log
```
