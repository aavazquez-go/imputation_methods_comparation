# Guía de ejecución remota de la revisión 02 (matriz de experimentos)

**Guía vigente** para ejecutar la matriz nueva de `EXP` =
`imputation_methods_comparation`, rama `review-02-benchmark`. Las guías
`GUIA_EJECUCION_OTRA_PC.md` y `docs/EJECUCION_OTRA_MAQUINA.md` son
**históricas**: describen otra rama, otra CLI y rutas/números de línea
antiguos; no las sigas.

Aquí el código se deja LISTO: **los experimentos NO se ejecutan en esta
máquina**. Se ejecutan en una máquina destino con GPU/CUDA 12.5 y mejores
prestaciones. Esta guía usa símbolos (`SCENARIOS`, `Checkpoint`,
`measure_energy`, `OLA_CONFIG`, `RESULT_METRICS`, `validate_meta`) y rutas;
no números de línea ni HEAD. El alcance y las horas están en
`docs/presupuesto_computacional.md`.

Resultado final buscado: `docs/imputation_results_v2.csv` en el repo del paper,
con el esquema `mechanism, rate, method, repetition, mae, error_rate, mse,
runtime_s, energy_kwh, seed`, más las figuras. El esquema del checkpoint es
`revision02-v3` (`RESULTS_SCHEMA`); el código es `CODE_VERSION`.

---

## 1. Prerrequisitos de la máquina destino

1. **Python 3.13** (probado con 3.13.18) y herramientas: `git`, `tee`,
   `sha256sum`, `nvidia-smi`. `tmux` es **opcional**: si no está instalado
   (ni `screen`), usa `nohup`/`setsid` (coreutils) para lanzar en segundo
   plano y desconectar SSH con seguridad (sección 9).
2. **Clonar la rama correcta** (no `main`, no `new-implementation-with-optuna`):

   ```bash
   git clone -b review-02-benchmark <URL-del-repo-EXP> imputation_methods_comparation
   cd imputation_methods_comparation
   git branch --show-current          # debe decir review-02-benchmark
   ```

3. **Entorno**: `python3.13 -m venv .venv` y
   `pip install -r requeriments.txt` (el fichero se llama así, con esa grafía).
   Instala el stack CUDA 12.5 fijado (`tensorflow[and-cuda]==2.21.0` y
   `nvidia-*-cu12`), `scipy`, `codecarbon`, `torch`, `pytorch-lightning`,
   `pytorch-tabnet`, `xgboost`, `lightgbm` y `kaleido==1.5.0`. `kaleido` es
   necesario para exportar las figuras de plotly/Optuna a `.pdf`.

   ```bash
   python3.13 -m venv .venv
   .venv/bin/python -m pip install --upgrade pip
   .venv/bin/python -m pip install -r requeriments.txt
   .venv/bin/python -c "import numpy,pandas,sklearn,scipy,optuna,tensorflow,codecarbon,kaleido; print('imports ok')"
   ```

4. **Dataset** (NO versionado; `datasets/` está ignorado): copiar
   `df_encoded.csv` a `datasets/df_encoded.csv` en la raíz del clon (≈773 MB,
   1 597 410 filas, 57 columnas: 33 numéricas `N*`/`F*` + 24 dummies) y
   verificar la integridad con `sha256sum`:

   ```bash
   sha256sum datasets/df_encoded.csv
   # 3ed6e837aa4701eb876c6fe5e314aa5a9feac19dfa43a5127ea7f0cfb60f2aa7
   ```

   Si el hash no coincide, detente: la matriz no es comparable. `main()` busca
   `datasets/df_encoded.csv` primero y luego rutas alternativas; no hace falta
   editar el código.

5. **GPU NVIDIA: comprobar el driver, NO asumir CUDA 12.5**. El stack fijado en
   `requeriments.txt` es CUDA 12.5 (`tensorflow[and-cuda]==2.21.0` +
   `nvidia-*-cu12==12.5.*`), pero el driver de la rama 550 (p. ej.
   `550.163.01`) es **CUDA 12.4**: según la compatibilidad de versión menor de
   NVIDIA, CUDA 12.5 GA exige driver **≥ 555.42.02** y CUDA 13.x (torch
   `+cu132`, CUDA 13.2, que `pip` puede instalar sin fijar) exige **≥ 580**.
   La familia 12.x tiene suelo 525, pero eso NO hace compatible un runtime
   12.5 con un driver 550. **No hace falta reinstalar ni actualizar el
   driver**: el código degrada a CPU explícito y automático (modo driver 550,
   sección 8), NVML sigue visible para `codecarbon`:

   ```bash
   nvidia-smi                       # driver 550 / CUDA 12.4: NO CUDA 12.5
   .venv/bin/python test_gpu.py     # en modo driver 550 NO imprime GPU:0
                                    # (GPU ocultada; síntoma esperado, §8)
   ```

6. **Línea base archivada**: `imputation_experiment_optuna_v2_baseline/`
   viaja con git; comprueba sus tres hashes antes de cualquier comparación:

   ```bash
   .venv/bin/python verify_baseline.py     # debe terminar con "línea base OK"
   ```

---

## 2. Verificación previa (sin experimentos)

Desde la raíz del clon, con el entorno listo:

```bash
.venv/bin/python -m unittest discover -s tests -v   # suite OK
.venv/bin/python imputation_experiment_optuna.py --dry-run   # lista los 13 escenarios y sale 0
.venv/bin/python imputation_experiment_optuna.py --smoke    # 1 repetición sintética 200x6
.venv/bin/python diagnose_partition3.py --smoke            # diagnóstico sintético 200x6
.venv/bin/python verify_baseline.py
.venv/bin/python test_gpu.py
```

- `--dry-run` usa `parse_args`/`print_scenarios`: valida `SCENARIOS`, imprime
  `results_schema=revision02-v3 code_version=revision02-1` y sale sin dataset,
  GPU, lock, checkpoint ni resultados.
- `--smoke` ejecuta 1 repetición sintética con `mean` sobre datos 200x6: sin
  dataset real, GPU, lock ni checkpoint.
- `diagnose_partition3.py --smoke` reproduce el diagnóstico sobre datos
  sintéticos 200x6 (incluida una columna de rango degenerado), sin dataset
  real, GPU, resultados ni escritura del informe del paper.
- `test_gpu.py` comprueba TensorFlow en `/GPU:0`: en modo driver 550 imprime
  `CPU:0` porque la GPU queda ocultada (esperado; sección 8), no `GPU:0`.
- Ninguna de estas comprobaciones debe dejar `results_v2/` con resultados,
  `.experiment.lock` ni `emissions.csv`.

---

## 3. Orden recomendado

1. **Piloto obligatorio** en `MCAR_20` para medir h/rep reales y confirmar el
   presupuesto (`docs/presupuesto_computacional.md`):

   ```bash
   .venv/bin/python imputation_experiment_optuna.py --scenario MCAR_20 --pilot --n-repeats 5 --resume 2>&1 | tee -a experiment.log
   # h = h/rep observada ≈ ([EFICIENCIA] runtime_s total del log) / (5 * 3600);
   # también se puede usar el rango de `finished_at` de las 5 líneas del checkpoint
   ```

   Para lanzar el piloto de forma desatendida y poder desconectar la sesión
   SSH con seguridad, usa `nohup`/`setsid` de la sección 9.

   **Paso esperado, no un incidente**: el piloto escribe
   `results_v2/MCAR_20/checkpoint_repetitions.jsonl` con `n_repeats=5` en el
   `meta`. Antes de lanzar la matriz, **saca ese directorio de `results_v2/`**
   para que la corrida definitiva empiece con un checkpoint limpio:

   ```bash
   mkdir -p /tmp/opencode
   mv results_v2/MCAR_20 /tmp/opencode/piloto_MCAR_20_5reps
   ```

   Motivo: `cp.validate_meta(meta)` se llama siempre y compara TODAS las claves
   del `meta`, `n_repeats` incluida; relanzar `MCAR_20` con 30 (o con 10 tras el
   recorte) sobre el checkpoint del piloto falla con «El checkpoint pertenece a
   otra configuración; difieren: n_repeats». El piloto se conserva fuera de
   `results_v2/` para medir `h` y para que `export_results.py` no lo vea.

   Si `h > 8 h/rep`, aplica el recorte del ruling: `--n-repeats 10` en los
   escenarios que no sean SME, documéntalo y consulta la sección 5 de
   `docs/presupuesto_computacional.md` (el recorte NO basta para hacer viable
   la corrida por sí solo).
2. **Los 12 escenarios** MCAR/MAR/MNAR × tasas 20/30/40/50, en orden:
   `MCAR_20 MCAR_30 MCAR_40 MCAR_50 MAR_20 MAR_30 MAR_40 MAR_50 MNAR_20 MNAR_30 MNAR_40 MNAR_50`.
3. **El mecanismo SME al final**: `SME_20` (regla `SME_RULE` en el `meta` del
   checkpoint; `error_rate_categorical` puede ser NaN/`null` por diseño).
4. **Diagnóstico de la repetición atípica 3** (`C43`/`C46`), DESPUÉS de los
   escenarios y ANTES de la exportación: sección 6. Usa la semilla exacta
   `654571518` sobre `MCAR_20` y actualiza
   `docs/analisis_particion_atipica.md` del paper. No lanza experimentos ni
   cambia `main.tex`; la decisión «forzar que no ocurra» / «30 repeticiones»
   se toma con la revisora tras ver los datos.

`N_REPEATS=30` es el valor por defecto de la CLI (30 repeticiones HoldOut
70/30 que exigen `main.tex` y `C46`); `--n-repeats N` lo sobreescribe. Las
semillas salen de `default_rng(42)`: las 5 de la línea base son el prefijo de
las 30 en cada corrida de 30 reps. **Las 5 reps del piloto NO se reutilizan**
(aunque sus semillas coincidan): `n_repeats` forma parte del `meta` y
`validate_meta` no permite mezclar 5 con 30. Lo que sí es idempotente es
relanzar con el MISMO `--n-repeats` tras un corte (sección 4).

---

## 4. Comando exacto por escenario (tmux / nohup, con --resume)

**Desde la raíz del clon**, en sesión persistente (las salidas son rutas
relativas al directorio de ejecución). Si no hay `tmux`, lanza desatendido
con `nohup`/`setsid` y desconecta SSH con seguridad según la sección 9:

```bash
tmux new -s exp
cd /ruta/a/imputation_methods_comparation
.venv/bin/python imputation_experiment_optuna.py --scenario MCAR_20 --n-repeats 30 --resume 2>&1 | tee -a experiment.log
```

`--resume` lee `Checkpoint` del escenario y salta las repeticiones ya
checkpointed; relanzar **el mismo comando con el mismo `--n-repeats`** tras un
corte es idempotente (el piloto de 5 reps ya se movió fuera de `results_v2/`
en la sección 3). Para recorrer la matriz completa, un bucle en la misma sesión. **Cada
escenario se copia DENTRO del bucle** (las salidas `results_*.csv` y `plots/`
son rutas COMPARTIDAS que el siguiente escenario sobreescribe) y **cualquier
fallo detiene el bucle**: `set -o pipefail` para que el `tee` no oculte el
exit del runner (que ahora propaga `SystemExit(1)`) y `|| break` en cada paso:

```bash
set -o pipefail
for id in MCAR_20 MCAR_30 MCAR_40 MCAR_50 MAR_20 MAR_30 MAR_40 MAR_50 \
          MNAR_20 MNAR_30 MNAR_40 MNAR_50 SME_20; do
  echo "=== $id $(date -Is) ===" | tee -a experiment.log || break
  .venv/bin/python imputation_experiment_optuna.py --scenario "$id" --n-repeats 30 --resume 2>&1 | tee -a experiment.log || break
  mkdir -p "results_v2/$id/plots" || break
  cp imputation_experiment_optuna/results_repeated_holdout.csv "results_v2/$id/" || break
  cp imputation_experiment_optuna/results_by_repeat.csv "results_v2/$id/" || break
  cp imputation_experiment_optuna/plots/*.png "results_v2/$id/plots/" || break
done
```

Si el bucle se detiene, el log indica el último `=== <id> ===`; relanza ESE
escenario con el mismo comando (`--resume`) antes de continuar con los demás.
Alternativa equivalente: `set -e` en la sesión en lugar de los `|| break`.

Alternativa sin `tmux`:

```bash
nohup .venv/bin/python imputation_experiment_optuna.py --scenario MCAR_20 --n-repeats 30 --resume >> experiment.log 2>&1 &
tail -f experiment.log
```

**No lances dos ejecuciones a la vez**: el lock `.experiment.lock` lo impide
(`acquire_experiment_lock`), pero evita confusiones. Con el recorte por >8 h/rep,
el bucle debe usar 10 en los 12 escenarios no SME y 30 en `SME_20`, desde el
principio (cada directorio de escenario se crea con su propio `n_repeats` y no
se cambia después):

```bash
set -o pipefail
for id in MCAR_20 MCAR_30 MCAR_40 MCAR_50 MAR_20 MAR_30 MAR_40 MAR_50 \
          MNAR_20 MNAR_30 MNAR_40 MNAR_50 SME_20; do
  reps=10
  if [ "$id" = SME_20 ]; then reps=30; fi
  echo "=== $id reps=$reps $(date -Is) ===" | tee -a experiment.log || break
  .venv/bin/python imputation_experiment_optuna.py --scenario "$id" --n-repeats "$reps" --resume 2>&1 | tee -a experiment.log || break
  mkdir -p "results_v2/$id/plots" || break
  cp imputation_experiment_optuna/results_repeated_holdout.csv "results_v2/$id/" || break
  cp imputation_experiment_optuna/results_by_repeat.csv "results_v2/$id/" || break
  cp imputation_experiment_optuna/plots/*.png "results_v2/$id/plots/" || break
done
```

Alcance fijado por el ruling del presupuesto: `OLA_CONFIG` fijo
(`tune_methods=[]`), **nunca Optuna por repetición**; 30 reps sobre muestra
estratificada de 50 000 (`stratified_sample_indices`, estrato = dummies
`N3_*`); 15 métodos del catálogo `METHOD_REGISTRY`; `measure_energy` mide
`runtime_s`/`energy_kwh` por (método, repetición) y los guarda en `efficiency`
del checkpoint.

---

## 5. Salidas esperadas

Por escenario `<id>`:

- `results_v2/<id>/checkpoint_repetitions.jsonl`: primera línea de `meta`
  (`random_state`, `n_repeats`, `n_trials_optuna`, `mechanism`,
  `missing_rate`, `test_size`, `inner_cv_splits`, `tune_methods`,
  `results_schema=revision02-v3`, `code_version`; `sme_rule` en `SME_20`) y una
  línea por repetición con `rep`, `rep_seed`, `results` (las 7 métricas de
  `RESULT_METRICS`), `best_params` y `efficiency`
  (`{metodo: {runtime_s, energy_kwh}}`). **Si un método falla** en una
  repetición (excepción capturada en el bucle de métodos), la repetición se
  guarda igualmente: las métricas de ese método quedan `null` y el registro
  incluye `"failed_methods": ["metodo", ...]` (se imprime `[AVISO] repetición
  N con métodos fallidos: ...`). Al reanudar con `--resume` esa repetición NO
  se re-ejecuta; `export_results.py` la exporta con celdas vacías para el método
  fallido. Sólo un fallo **fatal** fuera del bucle de métodos (no capturado)
  deja la repetición sin checkpointear para rehacerla. JSON estricto: los NaN se escriben
  `null`; `export_results.py` tolera además el literal `NaN` de checkpoints
  antiguos. El `meta` fija TODA la configuración (`n_repeats`,
  `n_trials_optuna`, `tune_methods`, `results_schema`, `code_version`): no
  cambies esos valores sobre un checkpoint existente. `export_results.py`
  exporta sólo los ids de `SCENARIOS_BY_ID` y omite con `[AVISO]` cualquier
  directorio ajeno, pero aun así mueve pilotos/copias fuera de `results_v2/`.
- CSV (ruta compartida por todos los escenarios):
  `imputation_experiment_optuna/results_repeated_holdout.csv` (agregados:
  mediana [Q1,Q3] y media±std por métrica) y
  `imputation_experiment_optuna/results_by_repeat.csv` (detalle por repetición).
  **El bucle de §4 ya los copia a `results_v2/<id>/` justo después de cada
  escenario** (`cp ... "results_v2/$id/" || break`), antes de lanzar el
  siguiente, para que no se pierdan. Si lanzas escenarios SUELTOS con el comando
  de §4, haz la copia a mano inmediatamente:

  ```bash
  id=MCAR_20
  mkdir -p "results_v2/$id/plots"
  cp imputation_experiment_optuna/results_repeated_holdout.csv "results_v2/$id/"
  cp imputation_experiment_optuna/results_by_repeat.csv "results_v2/$id/"
  ```

- Figuras en `imputation_experiment_optuna/plots/`: `boxplot_test_metrics.png`,
  `convergence_repetitions_mse.png`, `letter_value_runtime.png` (Letter-Value
  plot de `runtime_s`, como la Fig. 2 del OLA) y los diagnósticos de Optuna
  (vacíos con `OLA_CONFIG` fijo). El bucle de §4 las copia igualmente a
  `results_v2/<id>/plots/` (`cp .../plots/*.png ... || break`). La exportación
  a `.pdf` depende de `kaleido`.
- `experiment.log` en la raíz: traza de la corrida, avisos `[DEGRADACIÓN]` y
  resumen `[EFICIENCIA]`.
- `.experiment.lock` (transitorio, se borra al salir limpiamente).

`error_rate_categorical` = NaN/`null` en `SME_20` es **por diseño** (el
mecanismo no amputa dummies): nunca se convierte en 0, ni en los agregados,
ni en el CSV. `energy_kwh` = NaN cuando `codecarbon` no tiene NVML;
`runtime_s` se mide siempre.

**Métrica de los contrastes (PENDIENTE de alineación)**: el reporte imprime
`TESTS ESTADÍSTICOS (... DIAGNÓSTICA mse)` y `analysis.DEFAULT_METRIC='mse'`
fija el contraste de Friedman/Nemenyi y Wilcoxon+Holm sobre `mse`, que es una
métrica de **contraste diagnóstico**. Las primarias del artículo son MAE sobre
continuas y tasa de error sobre dummies; la alineación del default se difiere
a la pasada posterior a la corrida (ver checklist del paper,
`docs/pendiente_resultados.md` §4) y **NO se cambia ahora**.

---

## 6. Diagnóstico de la repetición atípica 3 (`C43`, `C46`)

Paso obligatorio **después de los escenarios y antes de la exportación**
(sección 7). **Desde la raíz del clon**, con el entorno y el dataset listos.
El hallazgo queda en `docs/analisis_particion_atipica.md` del
repo del paper, **no** en el discurso del artículo (`C11`, `C44`, `C49`):
`main.tex`, tablas y figuras no se tocan aquí.

```bash
PAPER=/ruta/al/repo-del-paper
.venv/bin/python diagnose_partition3.py --paper "$PAPER"
```

El script SÓLO LEE `datasets/df_encoded.csv`, la línea base archivada y los
checkpoints ya existentes en `results_v2/` (comprueba antes sus hashes con
`verify_baseline.py`, sección 1). Reproduce la partición de la repetición 3 con
la semilla exacta `654571518` usando las MISMAS funciones de producción
(`stratified_sample_indices`, `SafeMinMaxScaler`, escalado ANTES de amputar de
la Task 8 y `missingness.ampute` con `seed + 12345` en test); caracteriza la
distribución de variables amputadas frente a las demás repeticiones de
`default_rng(42)`; comprueba si hubo extrapolación en columnas de rango
degenerado (`C43`); y vuelca las métricas por método reales en el bloque
`D1`–`D5` del informe. Reescribe ÚNICAMENTE el bloque entre
`<!-- INICIO DIAGNOSTICO -->` y `<!-- FIN DIAGNOSTICO -->`: la decisión `C46`
(«forzar que no ocurra» o «30 repeticiones») y los campos `PENDIENTE` se
rellenan con la revisora tras ver los datos en esta máquina. Es idempotente y
no crea `results_v2/`, `.experiment.lock` ni `emissions.csv`; no ejecuta
experimentos, no inventa métricas y no modifica cifras ni figuras.

Si `results_v2/MCAR_20/checkpoint_repetitions.jsonl` aún no existe, avisa con
`[AVISO]` y deja `D4` como PENDIENTE en lugar de fabricar resultados. Para
otras rutas: `--dataset`, `--input`, `--baseline`, `--scenario`,
`--n-repeats` y `--report` (o `PAPER` en el entorno). La comprobación local sin
dataset real, GPU ni resultados es
`.venv/bin/python diagnose_partition3.py --smoke` (sección 2).

---

## 7. Generar el CSV del paper y copiar resultados/figuras

`export_results.py` SOLO LEE los checkpoints y escribe el CSV que se le indique
en `--output`; es idempotente (repetirlo produce el mismo fichero) y omite con
`[AVISO]` los directorios que no estén en `SCENARIOS_BY_ID` (pilotos/copias
`.old` archivadas), para que no aborten la exportación. En la máquina destino,
apuntando al repo del paper:

```bash
.venv/bin/python export_results.py --input results_v2 \
  --output /ruta/al/repo-del-paper/docs/imputation_results_v2.csv
```

`export_results.py` exige **registros y los 13 escenarios** antes de escribir
(si `main()` falló en un escenario o el bucle de §4 se detuvo, termina con
`FALLO: faltan N de 13 escenarios ...` y exit 1, SIN dejar un CSV parcial de
esquema correcto). Si eso ocurre, relanza el escenario que falta con §4 y
repite la exportación; `--allow-partial` es **sólo** para fixtures sintéticos.

Comprobación del esquema y de los NaN esperados (el CSV real SÍ tiene NaN por
diseño: `error_rate` en `SME_20` = 30 reps × 15 métodos = 450 celdas, y
`energy_kwh` si no hubo NVML; por eso se ignoran esas dos columnas en la
comprobación global y se cuentan los NaN de SME explícitamente):

```bash
.venv/bin/python -c "import pandas as pd; d=pd.read_csv('/ruta/al/repo-del-paper/docs/imputation_results_v2.csv'); print(d.shape, int(d.drop(columns=['error_rate','energy_kwh']).isna().sum().sum()), d[d.mechanism=='SME'].error_rate.isna().sum(), sorted(d.mechanism.unique()))"
```

Verificación con **fixture sintético** (sin experimentos, sin escribir el CSV
real en el repo del paper), mismo comando que en el plan:

```bash
.venv/bin/python export_results.py --input /tmp/opencode/fixture_v2 --output /tmp/opencode/imputation_results_v2.csv --allow-partial
.venv/bin/python -c "import pandas as pd; d=pd.read_csv('/tmp/opencode/imputation_results_v2.csv'); print(d.shape, d.isna().sum().sum(), sorted(d.mechanism.unique()))"
# esperado: 0 NaN y ['MAR', 'MCAR', 'MNAR'] (el fixture no incluye SME_20)
```

Copia de resultados y figuras al repo del paper (ruta de ejemplo
`$PAPER` = el worktree `revision-02-resolucion`):

```bash
PAPER=/ruta/al/repo-del-paper
# Opcional: archivar los CSV por escenario con nombres ÚNICOS (no sobreescribir)
mkdir -p "$PAPER/docs/resultados_por_escenario"
for id in MCAR_20 MAR_30 SME_20; do
  cp "results_v2/$id/results_repeated_holdout.csv" \
     "$PAPER/docs/resultados_por_escenario/${id}_results_repeated_holdout.csv"
done
# Figuras: las que el paper vaya a incluir, también con nombre inequívoco
cp results_v2/MCAR_20/plots/boxplot_test_metrics.png \
   "$PAPER/images/boxplot_test_metrics_MCAR_20.png"
cp results_v2/MCAR_20/plots/letter_value_runtime.png \
   "$PAPER/images/letter_value_runtime.png"
# Figura metodológica REAL: ya versionada en la rama revision-02-resolucion
# desde Task 2 (24 662 B, git add -f), NO copiarla de ningún checkout `main`.
# Sólo si el checkout careciera de ella, recuperarla de la propia rama:
git -C "$PAPER" ls-files --error-unmatch images/metodologia.pdf
# git -C "$PAPER" show HEAD:images/metodologia.pdf > "$PAPER/images/metodologia.pdf"
```

`docs/imputation_results_v2.csv` ya se generó directamente en `$PAPER/docs/`
con `export_results.py`; no lo escribas a mano ni lo comitee desde `EXP`.
`images/metodologia.pdf` es la figura real (24 662 B) **versionada en esta
rama** (`new file mode 100644` en el diff del paper, añadida con `git add -f`
porque `*.pdf` está en el `.gitignore`); `latexmk` la encuentra al clonar la
rama y no hace falta ningún checkout `main` (que puede no existir en destino).
Las figuras `.pdf` nuevas tampoco se versionan: usa `git add -f` sólo si el
paper debe incluirlas, y no sustituyas la figura real por un placeholder.

---

## 8. Resolución de problemas

| Síntoma | Causa y acción |
|---|---|
| `ValueError: ... otra configuración; difieren: n_repeats` de `validate_meta` tras el piloto | **Es el paso esperado del piloto, no un fallo**: `n_repeats=5` del piloto frente a 30/10 de la matriz. Ya está previsto en la sección 3: `mv results_v2/MCAR_20 /tmp/opencode/piloto_MCAR_20_5reps` (FUERA de `results_v2/`) y relanza con el `--n-repeats` definitivo. No dejes un `<id>.old` dentro de `results_v2/`. |
| `ValueError: El checkpoint pertenece a otro esquema de resultados` / `... otra configuración; difieren: ...` de `validate_meta` | Cambiaste `n_repeats`, `n_trials_optuna`, `tune_methods`, `results_schema`/`code_version` o `sme_rule` frente al `meta` guardado. No edites ni migres el checkpoint: **muévelo FUERA de `results_v2/`** (`mv results_v2/<id> /tmp/opencode/<id>_descartado`), conserva `RESULTS_SCHEMA=revision02-v3` y empieza de cero con el mismo comando. `export_results.py` omite con `[AVISO]` los directorios que no estén en `SCENARIOS_BY_ID`, así que un archivado accidental no aborta la exportación, pero no es excusa para dejarlos ahí. El checkpoint de la línea base de 5 reps está archivado y NUNCA se reanuda. |
| `Ya hay un experimento ejecutándose (...)` o `.experiment.lock` obsoleto | `cat .experiment.lock` y `ps -p <pid>`: si el PID/host ya no existen, `rm .experiment.lock` (o deja que `acquire_experiment_lock` limpie el lock obsoleto por host/pid). No copies el lock de otra máquina ni lances dos corridas a la vez. |
| `cudaGetDevice() failed. Status: CUDA driver version is insufficient for CUDA runtime version` (`InternalError` de TensorFlow al evaluar GAIN) | **Modo driver 550**: TF 2.21 trae CUDA 12.5 (≥ 555.42.02) y el driver 550 es CUDA 12.4. Causa: incompatibilidad de versión menor de CUDA, no una instalación rota. Solución automática, sin reinstalar: `configure_tf_gpu()` compara de forma ESTÁTICA el CUDA del build de TF (`tf.sysconfig.get_build_info()`) con la cabecera `CUDA Version` de `nvidia-smi` —sin ejecutar ninguna op de TF, que inicializaría el contexto eager y bloquearía la configuración—, llama `tf.config.set_visible_devices([], 'GPU')` **antes** de `set_memory_growth` e imprime `[AVISO] driver insuficiente; GAIN en CPU`; GAIN se ejecuta en CPU. Si no se puede determinar la compatibilidad, no se oculta la GPU. |
| `RuntimeError: The NVIDIA driver on your system is too old (found version 12040)` (autoencoder/transformer/tabnet al hacer `.to(device_)`) | `torch` sin fijar en `pip` puede traer `+cu132` (CUDA 13.2, ≥ 580); `torch.cuda.is_available()` da True dentro de la suite (TF/PL cargados), pero `torch.cuda.init()` falla con el driver 550. Solución automática: `clases.resolve_torch_device` valida la inicialización real de CUDA (también para `device='cuda'` explícito) y devuelve `'cpu'` con un único `[DEGRADACIÓN] driver NVIDIA insuficiente ...` por proceso. **OPCIÓN** para recuperar GPU en los 3 métodos Torch: el wheel `torch==2.6.0+cu124` del índice `https://download.pytorch.org/whl/cu124/` con `--extra-index-url https://pypi.org/simple` (comando y advertencias de compatibilidad con PL/tabnet en `requeriments.txt`). GAIN sigue en CPU con el driver 550 porque TF exige ≥ 555. |
| `CUDA out of memory. Tried to allocate ... MiB` en `transformer` (GPU de 12 GB) | **Causa**: `TransformerImputer._forward` construía una única máscara de atención `(B·nhead, p, p)` para las 35 000 filas de train (~1,8 GiB con `nhead=4`, `p=57`) y el `TransformerEncoder` procesaba todo el conjunto de golpe. **Ya resuelto**: `TorchModelImputer.fit` y `transform` procesan por mini-lotes de `torch_batch_size=512` (máscara por lote, ~27 MiB) y, al terminar cada método, el bucle libera referencias locales y llama a `torch.cuda.empty_cache()` si hay stack torch con CUDA. El transformer ya no debe fallar por OOM. Si un método falla aun así, la repetición NO se pierde: se checkpointea con `"failed_methods": [...]` (ver §5) y sus métricas salen como celdas vacías en el CSV; revisa `grep failed_methods results_v2/<id>/checkpoint_repetitions.jsonl` y `nvidia-smi`. No reduzcas muestra ni métodos por tu cuenta. |
| `Could not find cuda drivers`, `CUDA_ERROR_NO_DEVICE`, `test_gpu.py` imprime `CPU:0` | Con driver 550 es el **resultado esperado** de la degradación anterior (GPU ocultada), no un fallo de instalación: no reinstales `requeriments.txt` por esto. Si el driver fuera ≥ 580 (y ≥ 555 para TF), comprueba `nvidia-smi`, `test_gpu.py` y `LD_LIBRARY_PATH` de los `nvidia-*-cu12` del `.venv`. **Impacto**: sin GPU los métodos deep van en CPU (GAIN siempre), la matriz se encarece y las estimaciones de `docs/presupuesto_computacional.md` dejan de valer; el **piloto obligatorio** (§3) reestima `h/rep` y la regla de recorte **> 8 h/rep** (§3 y §5 del presupuesto) es la red de seguridad. |
| `[DEGRADACIÓN] codecarbon sin NVML/GPU o incompatible` | `codecarbon`/NVML no arranca: `runtime_s` se mide siempre con `perf_counter`, `energy_kwh` queda NaN/celda vacía (jamás 0) en `efficiency` y en el CSV. El aviso se emite **una sola vez por proceso**. Comprueba `nvidia-smi` y `.venv/bin/python -c "import codecarbon"`. No aborta la corrida. |
| Figuras `.pdf` no versionadas / `latexmk` falla por `images/metodologia.pdf` | `*.pdf` está en el `.gitignore` del paper, PERO la figura real (24 662 B) **sí está versionada en la rama `revision-02-resolucion`** desde Task 2 (`git add -f`); un clon de esa rama la trae. Comprueba `git -C "$PAPER" ls-files --error-unmatch images/metodologia.pdf` y recupérala de la propia rama con `git -C "$PAPER" show HEAD:images/metodologia.pdf > "$PAPER/images/metodologia.pdf"`. **No** la copies de un checkout `main` (puede no existir en destino) ni la sustituyas por un placeholder. Para exportar figuras plotly/Optuna a `.pdf` hace falta `kaleido==1.5.0`. |
| `Option 'bitcode-mdindex-threshold' registered more than once!` + `LLVM ERROR: inconsistency in registered CommandLine options` + `Abortado` (SIGABRT, p. ej. en `test_deep_catalog_keys_point_to_real_classes` o al evaluar los 3 métodos deep) | **Conflicto de orden de importación, ya resuelto**: `triton._C` (transitivo de `torch`/`pytorch-lightning`) registra opciones `llvm::cl` que TF 2.21/XLA-MLIR ya había registrado, y se produce un doble registro si Triton se carga **DESPUÉS** de TensorFlow (Python 3.13.5, `tensorflow 2.21.0`, `triton 3.9.0`). `clases.py` precarga `import_torch_stack()` **antes** de `import tensorflow as tf`, así que `import clases` (lo primero que hace `imputation_experiment_optuna.py` y la suite) deja el stack deep cargado en orden seguro; sin torch se degrada a `{'torch': None, ...}` y no cambia nada. No desinstalar ni fijar Triton: es dependencia transitiva de torch. `TF_ENABLE_ONEDNN_OPTS=0` **sólo silencia los avisos de oneDNN** (diferencias de redondeo), **no evita el aborto**. Si reaparece: comprobar que nadie importa TF antes de `clases` y ejecutar `.venv/bin/python -m unittest discover -s tests -v` (guardia en `tests/test_triton_import_order.py`). |
| `sha256sum` distinto o `[AVISO] No se encontró datasets/df_encoded.csv` | Dataset equivocado o mal copiado: vuelve a copiar `df_encoded.csv` a `datasets/` y compara el hash de la sección 1. El checkpoint valida metadatos, NO hashes del dataset. |
| `FALLO: no se encontró .../df_encoded.csv` o `FALLO al actualizar el informe` de `diagnose_partition3.py` | El diagnóstico (sección 6) necesita el dataset real y la PLANTILLA `docs/analisis_particion_atipica.md` con sus dos marcadores en `$PAPER`. Comprueba `--paper`/`--report`, que el fichero esté en el repo del paper (¡`docs/` está ignorado: `git add -f`!) y que no se hayan borrado `<!-- INICIO DIAGNOSTICO -->` / `<!-- FIN DIAGNOSTICO -->`. Con `--smoke` no hace falta nada de eso. |
| Piloto > 8 h/rep | Mueve el piloto fuera de `results_v2/` (sección 3), aplica el recorte del ruling con el bucle de la sección 4 (`--n-repeats 10` salvo `SME_20` con 30) y documéntalo en `experiment.log` y en el informe de cierre. **No creas que costará ≈14 h**: con `h > 8` h/rep observadas, 150 reps son >1200 h ≈50 días; véase la aritmética con `S` observado en `docs/presupuesto_computacional.md` (§5). El recorte reduce el coste un 62 % pero no hace viable la corrida por sí solo: acuerda un recorte adicional o una máquina más rápida con la revisora. No reduzcas métodos, muestra ni mecanismos por tu cuenta. |
| `results_repeated_holdout.csv` / `results_by_repeat.csv` sobreescritos | Esas dos rutas son compartidas por todos los escenarios: el bucle de §4 las copia a `results_v2/<id>/` dentro del propio bucle (`|| break`), y las figuras a `results_v2/<id>/plots/`. En ejecuciones sueltas, usa el bloque de copia manual de §5 justo después de cada escenario. El checkpoint SÍ es por escenario, así que `--resume` no mezcla resultados. |
| Se cortó SSH / `Session closed` / ¿sigue el proceso? | Con `nohup` o `setsid` (sección 9) el proceso sobrevive al cierre de SSH; sin `tmux`/`screen` (si existieran) comprueba al reconectar con `pgrep -af imputation_experiment_optuna`, `cat experiment.pid`/`cat matrix.pid`, `.experiment.lock` y `tail -n 20 experiment.log`. Si no está activo, relanza con `--resume` y el mismo `--n-repeats` (sección 9). |
| Un escenario falla en silencio o `FALLO: faltan N de 13 escenarios ...` en `export_results.py` | `imputation_experiment_optuna.main()` propaga `SystemExit(1)` (`[AVISO]` de degradación NO es un fallo); el bucle de §4 usa `set -o pipefail` + `|| break` para detenerse y conservar las salidas ya copiadas. Mira el último `=== <id> ===` de `experiment.log`, relanza ESE escenario con §4 (`--resume`) y repite la exportación. `export_results.py` no escribe CSV parcial; `--allow-partial` es exclusivo de fixtures. |

---

## 9. Sesión persistente y reconexión SSH (sin tmux)

La máquina destino puede **no tener `tmux` ni sudo**. Comprueba las utilidades
disponibles antes de lanzar:

```bash
command -v tmux screen nohup setsid
```

`nohup` y `setsid` son de coreutils y están siempre; `tmux`/`screen` son
opcionales. Si existieran, puedes usarlos (`tmux new -s exp`, `Ctrl-b d` para
desacoplar y `tmux attach -t exp` para volver; `screen -S exp`, `Ctrl-a d` y
`screen -r exp`). Sin ellos, usa `nohup`/`setsid`.

### Lanzar el piloto desatendido

```bash
cd /ruta/a/imputation_methods_comparation
nohup .venv/bin/python -u imputation_experiment_optuna.py \
  --scenario MCAR_20 --pilot --n-repeats 5 --resume \
  >> experiment.log 2>&1 &
echo $! > experiment.pid
```

- `nohup` ignora `SIGHUP` al cerrar SSH; `-u` evita el buffering de Python
  en el log; `&` lo pasa a segundo plano y `$!` guarda el PID.
- `setsid nohup ... &` desliga aún más (nueva sesión sin terminal de
  control); también puedes ejecutar `disown` tras el `&`.
- Al terminar, mueve el piloto fuera de `results_v2/` antes de la matriz
  (sección 3).

### Matriz de los 13 escenarios sin tmux

Crea `run_matrix.sh` con el bucle completo (los 13 ids), que registra cada
escenario y copia las salidas compartidas DENTRO del bucle, con
`set -o pipefail` y `|| break` para detenerse ante el primer fallo:

```bash
cat > run_matrix.sh <<'EOF'
#!/usr/bin/env bash
set -o pipefail
for id in MCAR_20 MCAR_30 MCAR_40 MCAR_50 MAR_20 MAR_30 MAR_40 MAR_50 \
          MNAR_20 MNAR_30 MNAR_40 MNAR_50 SME_20; do
  echo "=== $id $(date -Is) ===" >> experiment.log || break
  .venv/bin/python -u imputation_experiment_optuna.py --scenario "$id" --n-repeats 30 --resume >> experiment.log 2>&1 || break
  mkdir -p "results_v2/$id/plots" || break
  cp imputation_experiment_optuna/results_repeated_holdout.csv "results_v2/$id/" || break
  cp imputation_experiment_optuna/results_by_repeat.csv "results_v2/$id/" || break
  cp imputation_experiment_optuna/plots/*.png "results_v2/$id/plots/" || break
done
echo "=== FIN $(date -Is) ===" >> experiment.log
EOF
chmod +x run_matrix.sh
nohup bash run_matrix.sh > /dev/null 2>&1 &
echo $! > matrix.pid
```

Puedes desconectar SSH inmediatamente: `bash run_matrix.sh` hereda el
`nohup` y sigue en segundo plano. No uses `sudo` ni instales nada.

### Al reconectar por SSH

```bash
cd /ruta/a/imputation_methods_comparation
pgrep -af imputation_experiment_optuna || echo "runner no activo"
ps -p "$(cat matrix.pid 2>/dev/null)" -o pid,etime,cmd 2>/dev/null
cat .experiment.lock 2>/dev/null; echo
grep '^=== ' experiment.log | tail -3
tail -n 20 experiment.log
```

Resumen de checkpoints por escenario (primera línea `meta` con `n_repeats`,
líneas con `rep`/`finished_at`):

```bash
.venv/bin/python - <<'PY'
import json, pathlib
for f in sorted(pathlib.Path('results_v2').glob('*/checkpoint_repetitions.jsonl')):
    recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    meta = next((r for r in recs if 'n_repeats' in r), {})
    reps = sorted(r['rep'] for r in recs if 'rep' in r)
    last = max((r.get('finished_at','') for r in recs if 'rep' in r), default='-')
    print(f"{f.parent.name:8s} {len(reps):2d}/{meta.get('n_repeats','?'):>2} reps  hechas={reps}  última={last}")
PY
```

### Reanudar tras un corte

- Relanza el MISMO escenario con el MISMO `--n-repeats` y `--resume`:
  `--resume` salta las repeticiones ya escritas en el checkpoint; una
  repetición interrumpida no se checkpointea y se rehace.
- Si se paró el bucle, `grep '^=== ' experiment.log | tail -3` muestra el
  último escenario; puedes relanzar `run_matrix.sh` entero (los escenarios
  terminados salen en segundos) o ese escenario suelto con `--resume`.
- Un `.experiment.lock` huérfano lo limpia el runner si su PID ya no existe;
  si no, `rm .experiment.lock` (sección 8).
- **No lances dos ejecuciones a la vez** (lock y checkpoints se corromperían).
