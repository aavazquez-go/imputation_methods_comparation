# Estado inicial del código de experimentos (revisión 02)

Inventario de partida para la matriz de la revisión 02, tomado **antes** de
cualquier cambio de código y sin ejecutar experimentos en esta máquina.

- Fecha: 2026-12-16
- Repo: `EXP` = `/media/datos/WORKSPACE/DOCTORADO/05_imputation_methods_comparation`
- Rama: `review-02-benchmark` (creada en el setup del plan sobre `cdfa666`)
- HEAD: `cdfa666`; working tree limpio
- Entorno: `.venv/bin/python` = **Python 3.13.18**
- Dataset: `datasets/df_encoded.csv` (ignorado en git), 773 MB, 1 597 410 filas,
  57 columnas (33 numéricas `N*`/`F*` + 24 dummies)
  `sha256 = 3ed6e837aa4701eb876c6fe5e314aa5a9feac19dfa43a5127ea7f0cfb60f2aa7`
  (prefijo documentado: `3ed6e837aa4701eb`)
- `.experiment.lock`: **no existe** (no hay lock obsoleto; es fichero no
  versionado)
- Guía vigente para la nueva matriz: `GUIA_EJECUCION_REVISION02.md` (Task 10).
  `GUIA_EJECUCION_OTRA_PC.md` y `docs/EJECUCION_OTRA_MAQUINA.md` están
  **desactualizadas** (HEAD `ac5907e`, números de línea, rutas) y son históricas.

## 1. Verificación del entorno

```
git status --porcelain                 # vacío (limpio)
git branch --show-current             # review-02-benchmark
git rev-parse --short HEAD            # cdfa666
.venv/bin/python --version            # Python 3.13.18
sha256sum datasets/df_encoded.csv | head -c 16   # 3ed6e837aa4701eb
.venv/bin/python -c "import numpy,pandas,sklearn,optuna; print('imports ok')"  # imports ok
.venv/bin/python -m unittest discover -s tests -v  # Ran 24 tests in 0.117s / OK
.venv/bin/python verify_baseline.py               # línea base OK (3 hashes)
```

Suite: `tests/test_experiment_state.py`, `tests/test_resume.py`,
`tests/test_script_lock.py`. No se ejecutó ningún experimento ni se leyó el
dataset real para la corrida (sólo `sha256sum`).

## 2. Dependencias y requisitos de la máquina destino

Instaladas en `.venv` (versiones de `pip list`): `numpy==2.5.4`,
`pandas==3.0.6`, `scikit-learn==1.9.1`, `optuna==5.0.0`, `matplotlib==3.11.2`,
`seaborn==0.13.2`, `fancyimpute==0.7.0`, `plotly==7.1.0`,
`tensorflow==2.21.0`, `scipy==1.18.1`, `kaleido==1.5.0`.

Declaradas en `requeriments.txt`: las obligatorias/optativas de arriba salvo
`scipy` y `kaleido` (presentes en el venv como dependencias transitivas, **no
fijadas**), y con el stack CUDA 12.5 fijado (`nvidia-*-cu12`) para TensorFlow
2.21.0.

No garantizadas por `requeriments.txt`, y por tanto que **debe declarar e
instalar la máquina destino** (no se exigen aquí porque esta tarea es sólo
inventario y tests):

| Paquete | Estado aquí | Motivo |
|---|---|---|
| `kaleido` | venv OK, **ausente de `requeriments.txt`** | exportación de figuras plotly a `.pdf` |
| `scipy` | venv OK, **ausente de `requeriments.txt`** | tests estadísticos (Tasks 9) |
| `codecarbon` | ausente del venv y de `requeriments.txt` | eficiencia energética |
| `torch` | ausente | `autoencoder`/`transformer`/`tabnet` |
| `pytorch-tabnet` | ausente | `tabnet` |

**GPU/CUDA 12.5**: se exige en la **máquina destino**, no en esta. Aquí
`tensorflow` importa pero no hay GPU: los tests avisan `Could not find cuda
drivers`, `CUDA_ERROR_NO_DEVICE`, `nvidia-smi` no está disponible, y
`imputation_experiment_optuna.py:21-27` informa «No hay GPU visible; el script
puede continuar con TensorFlow en CPU». Eso **no bloquea** esta tarea: la suite pasa
en CPU. En destino se requiere GPU NVIDIA (RTX 3060 o superior) con driver de
la rama 550 y CUDA 12.5 para `tensorflow[and-cuda]==2.21.0`, `gain` y los
modelos de DL, además de `codecarbon` con NVML visible.

## 3. Mapa de símbolos y líneas (HEAD `cdfa666`, verificado)

| Fichero | Símbolo | Línea | Papel |
|---|---|---|---|
| `clases.py` | `SafeMinMaxScaler` | 44 | Escalado [0,1] a prueba de columnas de rango nulo |
| | `GAIN`, `SoftImputeCustom`, `MissForestWrapper` | 88, 218, 288 | Modelos propios, **transductivos** (`transform` = `fit_transform`) |
| | `ImputationExperiment.setup_imputers` | 372 | `self.imputation_methods`: 7 métodos (`mean`, `median`, `most_frequent`, `mice_hgb`, `miss_forest`, `gain`, `soft_impute`) |
| | `create_dataset_with_missingness` | 438 | MCAR Bernoulli (`np.random.random(X.shape) < missing_rate`) — **no usado en el flujo activo** |
| | `_select_not_missing_values_tuples` | 554 | Filas completas (944 364) |
| | `_build_imputer_with_params` | 575 | Cadena `if/elif` hardcodeada por método; fallback `deepcopy` |
| | `run_experiment` | 689 | Camino antiguo 5-fold CV (generó `output.txt`) |
| | `tune_with_optuna` | 947 | Espacios de búsqueda en `objective` (984-1016), `is_transductive` hardcodeado (1020), `TPESampler(seed=rs)` |
| | `run_experiment_repeated_holdout` | 1113 | **Flujo activo**: 70/30, máscaras in situ (1203-1212), checkpoint (1260-1266), agregados (1269-1296) |
| | `_evaluate_final_holdout` | 1298 | Escalado en train, evalúa solo celdas NaN del test; devuelve **solo** `{mse, mae, r2}` (1351-1355) |
| | `generate_repeated_holdout_report` | 1357 | Ordena por **mediana de MSE** (1381) |
| | `plot_repeated_holdout_boxplot`, `plot_convergence_repetitions` | 1399, 1443 | 3 paneles fijos; convergencia de medias |
| `imputation_experiment_optuna.py` | Constantes `N_REPEATS=5`, `N_TRIALS_OPTUNA=20`, `MISSING_RATE=0.2`, `TEST_SIZE=0.3`, `INNER_CV_SPLITS=5`, `SEED=42` | 30-35 | **Toda la config son constantes de módulo, sin CLI** |
| | `main()` | 59-208 | Lock → `Checkpoint()` + `validate_meta` → datos → submuestra 50 000 (114-120) → `run_experiment_repeated_holdout` (127-139) → reportes/figuras → 2 CSV (186-199) |
| | GPU `set_memory_growth` | 21-27 | CUDA 12.5 fijado en `requeriments.txt` |
| `experiment_state.py` | `acquire_experiment_lock` / `.experiment.lock` | 27 | Lock atómico PID+host |
| | `CHECKPOINT_PATH` | 111-115 | **Ruta única y fija** |
| | `Checkpoint.validate_meta` | 175 | Compara todas las claves del `meta`; cambiar la config invalida el checkpoint |
| | `Checkpoint.append_rep` | 191 | 1 línea JSONL por repetición con `rep`, `rep_seed`, `results`, `best_params` |
| `tests/` | 24 tests | — | `tests/test_resume.py`, `test_script_lock.py`, `test_experiment_state.py` |

## 4. Estado de partida exacto de la corrida

`meta` del checkpoint:

```
{"random_state": 42, "n_repeats": 5, "n_trials_optuna": 20,
 "missing_rate": 0.2, "test_size": 0.3, "inner_cv_splits": 5,
 "tune_methods": ["miss_forest", "mice_hgb", "soft_impute", "gain"]}
```

**Las 5 semillas** (`default_rng(42)`), en orden de repetición:

| rep | `rep_seed` | `finished_at` |
|---|---|---|
| 1 | `89250953` | 2026-12-01T20:04:13 |
| 2 | `773956048` | 2026-12-02T05:10:21 |
| 3 | `654571518` | 2026-12-02T13:55:10 |
| 4 | `438878439` | 2026-12-02T22:12:53 |
| 5 | `433015235` | 2026-12-03T11:14:50 |

**Coste observado ≈39 h** (≈9–13 h/rep; 5 reps × 7 métodos × 4 tuneados con
20 trials × 5 folds). La rep 3 (`654571518`) es la partición atípica que
diagnosticará la Task 11.

`X = df.values` en `imputation_experiment_optuna.py:112-114` **pierde los
nombres de columna**. Mecanismo actual: **MCAR**; no hay MAR/MNAR en ningún
`.py`. Las salidas activas viven en `imputation_experiment_optuna/`
(`checkpoint_repetitions.jsonl`, `results_repeated_holdout.csv`,
`results_by_repeat.csv`, `plots/`).

## 5. Línea base archivada

Copia inmutable en `imputation_experiment_optuna_v2_baseline/`: los tres
ficheros de las 5 reps, con hashes en su `README.md` y versionados en git.
El modo `0444` de este checkout es **protección sólo local**: git versiona
únicamente el bit de ejecución (`new file mode 100644`), así que un clon en la
máquina destino produce ficheros `0644` escribibles. La garantía que viaja con
git es `verify_baseline.py` (comprueba la tabla de hashes del `README.md`; sale
0 si los 3 coinciden y 1 si falta o se alteró alguno), que debe ejecutarse allí
antes de cualquier comparación:

- `checkpoint_repetitions.jsonl` — `51adf69f91f084cf7f2911024a565b7e0e4e1792741dd1d5847820a01f911441`
- `results_repeated_holdout.csv` — `ca65d1ab57faa8ab3e7bda817b4513a20d8d2c9ce6a50082bfb228f5f61c332e`
- `results_by_repeat.csv` — `01493ea0601d439b56bfff762ccad63fd7de3442ed533483e61e2281cc6691a9`

Los hashes coinciden con los originales de `imputation_experiment_optuna/` y
se verifican con `.venv/bin/python verify_baseline.py` desde la raíz de `EXP`
(acepta un directorio alternativo para comprobar una copia).
**No se borra ni se modifica** `imputation_experiment_optuna/checkpoint_repetitions.jsonl`
(la Task 5 cambiará el `meta` esperado y la ruta del checkpoint); el archivo sirve para comparar, nunca para
reanudar una corrida nueva.

## 6. Deuda técnica que los comentarios obligan a arreglar

- Transductividad hardcodeada en 5 sitios (`clases.py:470, 647, 1020, 1238,
  1308`) y bloque muerto 1238-1250.
- `GAIN.transform` (214) y `MissForestWrapper.transform` (353) **reentrenan
  sobre el test** vía `_evaluate_final_holdout:1321-1324` → fuga de
  información, afecta a `C25`, `C30`, `C31`.
- El escalado se ajusta **después** de amputar, sobre valores observados →
  sesga comparativas MAR/MNAR.
- `tune_with_optuna` con `metric='r2'` invierte la dirección (1094/1096); hoy
  se usa `mse`, no afecta.
- Tiempos solo en el camino 5-fold (`:487-504`, `mean_time`), **no** en el
  flujo Optuna; sin energía, sin tests estadísticos, sin Error Rate.
- Guías con números de línea/HEAD desactualizados; `README.md` describe el
  experimento antiguo; `kaleido` ausente de `requeriments.txt`.

A esto se suma lo que exige la revisión: config por escenarios y `meta`
ampliado, MCAR/MAR/MNAR + tasas 20–50 %, catálogo de 15 métodos, 30
repeticiones 70/30, métricas MAE/Error Rate y partición interna de validación
(véase el plan `2026-12-16-resolucion-revision-02.md`).

## 7. Notas de versionado

`docs/` está en `.gitignore` (`.gitignore:221`). Este informe **se versiona con
`git add -f docs/estado_inicial_revision02.md`** para que viaje con la rama
`review-02-benchmark` a la máquina destino y aparezca en la revisión de la
tarea; los documentos que añadan las Tasks 10/11 en `docs/` deberán hacer lo
mismo si se quiere que estén en el clon. `imputation_experiment_optuna_v2_baseline/`
no está ignorado y se versiona con `git add` normal.
