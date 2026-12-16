> **HISTÓRICA — NO SEGUIR (revisión 02).** Esta guía está desactualizada:
> describe la rama `new-implementation-with-optuna`, un HEAD antiguo, números de
> línea y una CLI sin `--scenario`/`--resume`/`--dry-run`/`--smoke`. La guía
> vigente para la matriz nueva es **`GUIA_EJECUCION_REVISION02.md`**
> (rama `review-02-benchmark`, ejecución en la máquina destino), junto con
> `docs/presupuesto_computacional.md` y `export_results.py`. Se conserva sólo
> como referencia histórica del experimento de 5 repeticiones.

# Guía para ejecutar el experimento en otra PC (histórica)

Procedimiento para reproducir `imputation_experiment_optuna.py` en una máquina distinta, incluyendo dataset, entorno, ejecución, salidas y reanudación.

## 1. Obtener el código

```bash
git clone git@github-ugr:aavazquez-go/imputation_methods_comparation.git
cd imputation_methods_comparation
git checkout new-implementation-with-optuna
git pull --ff-only
git rev-parse --short HEAD
```

El HEAD debe ser `ac5907e`. Si usas HTTPS en lugar de SSH:

```bash
git clone https://github.com/aavazquez-go/imputation_methods_comparation.git
```

`main` está más atrás (`47d9730`); usa la rama `new-implementation-with-optuna`.

## 2. Copiar el dataset

El dataset **no va en git** (`datasets/` está ignorado). Cópialo a mano. La forma más fácil, sin editar código, es dejarlo en la raíz del repo con este nombre:

```text
df_encoded.csv
```

El script busca primero `/media/datos/WORKSPACE/DOCTORADO/datasets/df_encoded.csv`; como en la otra PC no existirá, caerá en la alternativa `df_encoded.csv` relativa al directorio desde el que ejecutes.

Si quieres ponerlo en otra ruta, edita `imputation_experiment_optuna.py:84`. Para verificar que es el mismo dataset:

```bash
sha256sum df_encoded.csv
```

y compara el valor con el de la PC original.

## 3. Entorno Python

Requiere Python 3.13 (probado con 3.13.16/3.13.18). El archivo se llama `requeriments.txt` —con esa grafía—:

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requeriments.txt
```

Ese archivo instala `optuna`, `tensorflow`, `fancyimpute`, etc. Aunque `tensorflow` figura como opcional, `gain` está en `tune_methods_list`, así que conviene instalarlo para que los resultados sean comparables.

Verificación rápida:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Debe terminar con `Ran 24 tests ... OK`.

## 4. Ejecutar

**Desde la raíz del repo** (las salidas son rutas relativas):

```bash
.venv/bin/python imputation_experiment_optuna.py 2>&1 | tee experimento_nuevo.log
```

Si ya activaste el venv, basta:

```bash
python imputation_experiment_optuna.py 2>&1 | tee experimento_nuevo.log
```

Como es largo y pesado, mejor dentro de `tmux`/`screen` para que no muera si se cae el SSH:

```bash
tmux new -s exp
source .venv/bin/activate
python imputation_experiment_optuna.py 2>&1 | tee experimento_nuevo.log
```

No lances dos ejecuciones a la vez: el lock lo impide, pero evita confusiones.

## 5. Qué verás y dónde quedan los resultados

En consola: `REPETICIÓN k/5`, avisos de Optuna y el ranking final.

En `imputation_experiment_optuna/`:

- `checkpoint_repetitions.jsonl` — progreso por repetición.
- `results_repeated_holdout.csv`
- `results_by_repeat.csv`
- `plots/*.png`

En la raíz del repo: `.experiment.lock`, que se borra solo al salir limpiamente.

## 6. Si se corta y quieres reanudar

Vuelve a ejecutar exactamente el mismo comando. El checkpoint se lee solo y verás:

```text
Reanudando desde la repetición N
```

Reglas importantes:

- **No copies `.experiment.lock`** de la PC original a la otra. Si queda uno viejo, el código lo detecta como obsoleto por `host`/`pid` y lo borra; si llega a quedarse trabado por un PID reciclado, haz `rm .experiment.lock`.
- **Si quieres continuar el progreso de la PC original**, copia también:

  ```text
  imputation_experiment_optuna/checkpoint_repetitions.jsonl
  ```

  a la misma ruta relativa en la otra PC, y **no cambies las constantes** de `imputation_experiment_optuna.py:20-25`:

  ```python
  N_REPEATS = 5
  N_TRIALS_OPTUNA = 20
  MISSING_RATE = 0.2
  TEST_SIZE = 0.3
  INNER_CV_SPLITS = 5
  SEED = 42
  ```

  Si cambias `N_REPEATS` o `N_TRIALS_OPTUNA`, `validate_meta` lanzará `ValueError` para no mezclar configuraciones. En ese caso, borra el checkpoint y empieza de cero.
- Asegúrate de que el `df_encoded.csv` sea el mismo; el checkpoint valida metadatos, pero no hashes del dataset.

## 7. Si quieres la configuración grande

La configuración actual es 5 repeticiones × 20 trials. Para la del log antiguo (10 × 30), edita `imputation_experiment_optuna.py:20-21`:

```python
N_REPEATS = 10
N_TRIALS_OPTUNA = 30
```

Pero eso invalida cualquier checkpoint existente: empieza sin `checkpoint_repetitions.jsonl`.
