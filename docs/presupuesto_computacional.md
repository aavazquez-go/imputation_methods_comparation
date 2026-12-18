# Presupuesto computacional de la matriz de la revisión 02

Documento de alcance para la ejecución **en la máquina destino**. Aquí no se
ejecutan experimentos: el código queda listo en la rama `review-02-benchmark`
y la guía vigente es `GUIA_EJECUCION_REVISION02.md`. Referencias a símbolos
(`SCENARIOS`, `OLA_CONFIG`, `measure_energy`, `Checkpoint`) y rutas, no a
números de línea ni a HEAD.

## 1. Línea base observada

- **≈39 h** para **5 repeticiones × 7 métodos × 4 tuneados** con **20 trials × 5 folds** de Optuna por repetición (la muestra ya era de 50 000 filas).
- ≈7,8 h/rep de media (rango observado ≈9–13 h/rep; las 5 semillas son el prefijo de `default_rng(42)`).
- El coste está dominado por la búsqueda: 4 × 20 × 5 = **400 ajustes internos** por repetición, frente a 7 ajustes finales. Es decir ≈98 % del tiempo es Optuna, no la evaluación de los métodos.

## 2. Matriz ingenua (descartada)

La matriz ingenua —**12 escenarios × 30 repeticiones × 15 métodos con Optuna por repetición**— es **≈72× ese coste**:

- (12 × 30) / 5 = **72** veces las repeticiones de la línea base ⇒ **72 × 39 h ≈ 2808 h ≈ 117 días** continuos.
- Ese factor 72 es optimista: ignora los 15 métodos frente a los 7 de la línea base (×15/7) y el escenario `SME_20` (13 escenarios en `SCENARIOS`). Con esos dos términos sería ≈167× ≈6500 h ≈9 meses.
- Por tanto **no se ejecuta**: Optuna por repetición queda fuera del alcance.

## 3. Alcance fijado por ruling del controlador

1. **Tunar una sola vez por (mecanismo, tasa, método) o usar `OLA_CONFIG` fijo; NUNCA Optuna por repetición.** El código elige la vía mínima: `main()` pasa `tune_methods=[]` y el `meta` del checkpoint declara la lista vacía, de modo que `validate_meta` no mezcla configuraciones. `TUNE_METHODS` sigue disponible para una eventual corrida de ajuste único en destino.
2. **30 repeticiones** HoldOut 70/30 en todos los escenarios (los 13 de `SCENARIOS`, incluido `SME_20`), como exigen `main.tex` y `C46`; `N_REPEATS=30` es el valor por defecto de la CLI y `--n-repeats N` lo sobreescribe. Las semillas siguen saliendo de `default_rng(42)`: las 5 de la línea base (`89250953`, `773956048`, `654571518`, `438878439`, `433015235`) son las 5 primeras.
3. **Muestra estratificada de 50 000** tuplas completas (estrato = sector, dummies `N3_*`, vía `stratified_sample_indices`), determinista, en lugar del muestreo uniforme anterior.
4. **Piloto obligatorio primero**: `--scenario MCAR_20 --pilot --n-repeats 5` para medir h/rep reales en destino antes de lanzar la matriz.
5. `runtime_s`/`energy_kwh` se miden por (método, repetición) con `measure_energy` (codecarbon `OfflineEmissionsTracker`), cableado en `run_experiment_repeated_holdout` y guardado en `efficiency` del `Checkpoint`; sin NVML degrada a `runtime_s` medido y `energy_kwh` vacío, con un único aviso por proceso.

## 4. Estimación de horas en la máquina destino (escalado desde la línea base)

Modelo transparente, no una promesa: con 39 h / (5 × 407) ≈ **1,15 min por ajuste+evaluación** de un método sobre 35 000 filas de entrenamiento (70 % de 50 000) en la máquina de la línea base.

| Concepto | Cuenta | Horas |
|---|---|---|
| Una repetición con `OLA_CONFIG` fijo y 15 métodos | 15 × 1,15 min ≈ 17 min | ≈0,29 h/rep (máquina de la línea base) |
| Matriz completa | 13 escenarios × 30 reps × 0,29 h | **≈113 h ≈4,7 días** (máquina de la línea base) |
| Con aceleración ×3 en destino (GPU/CUDA 12.5; **hipótesis a confirmar con el piloto**) | 113 / 3 | **≈38 h ≈1,6 días** |
| Con aceleración ×5 | 113 / 5 | ≈23 h ≈1 día |
| Sobremedida de `codecarbon` | 13 × 30 × 15 = 5850 arranques de tracker, ≈1 s cada uno | ≈1,6 h (≈4 %) |

**Modo driver 550 (CPU para los métodos deep)**: estas estimaciones asumen GPU en destino (el factor ×3/×5 es aceleración GPU/CUDA 12.5). Con driver 550.163.01 (CUDA 12.4), TF cu12.5 exige ≥ 555.42.02 y torch `+cu132` ≥ 580: el código degrada a CPU explícito y automático —GAIN siempre en CPU, autoencoder/transformer/tabnet tras validar `torch.cuda.init()`— con avisos (§8 de `GUIA_EJECUCION_REVISION02.md`). Los métodos deep se encarecen, así que el **piloto obligatorio** (§3, punto 4) debe reestimar `h/rep` en este modo: la `S` y el `390·h` observados sustituyen a la hipótesis ×3; la regla de recorte **> 8 h/rep** (§5) sigue vigente como red de seguridad.

La estimación de destino se obtiene escalando la línea base por (i) supresión de los 400 ajustes de Optuna por repetición, (ii) 15 métodos en vez de 7, (iii) 390 repeticiones en vez de 5 y (iv) el factor de aceleración `S` medido en el piloto: **≈113 h / S**. Si el piloto mide `h` h/rep, **`S = 0,29/h`** y por tanto la matriz completa cuesta `390·h = 113/S` horas: el valor observado sustituye a la hipótesis ×3 (`h ≈ 0,29/3 ≈ 0,10`). Hasta el piloto, ×3 es sólo una hipótesis de planificación. El coste de `analysis.measure_energy` se añade aparte y no se usa para justificar recortes.

## 5. Si el piloto remoto supera 8 h/rep

Ruling del controlador: **se reducen a 10 las repeticiones de los escenarios que no sean SME** y se documenta en el informe de cierre (menos potencia estadística de la que pide `C46`, consecuencia visible y reversible). `SME_20` conserva sus 30 repeticiones por ser la aportación nueva. Esta regla **sigue vigente también en modo driver 550 (CPU para deep)**: allí el piloto mide el coste real sin GPU y es la red de seguridad del presupuesto.

- Comando por escenario recortado: `--n-repeats 10` (el resto de flags igual); `SME_20`: `--n-repeats 30`. Cada escenario arranca con un checkpoint limpio con ESE `n_repeats`; el piloto de 5 reps se mueve fuera de `results_v2/` antes de lanzar (`GUIA_EJECUCION_REVISION02.md`, §3).
- Total: 12 × 10 + 30 = **150 repeticiones** frente a 390 (≈38 % del presupuesto). **Aritmética derivada de la `S` observada en el piloto**: con `h > 8` h/rep, `S = 0,29/h < 0,037` y el coste es `150·h > 1200 h ≈50 días` (frente a `390·h > 3120 h ≈130 días` sin recortar); en términos del modelo, `≈43/S h`, no los ≈14 h con ×3 de la sección 4, cuya premisa (`h ≈ 0,10`) es incompatible con `h > 8`. El recorte reduce el coste un 62 % pero **NO hace viable la corrida por sí solo**: hay que acordar un recorte adicional o una máquina más rápida con la revisora antes de lanzar, y documentarlo.
- Las semillas siguen siendo el prefijo de `default_rng(42)` (reps 1–10 de cada escenario), pero un checkpoint de 30 reps **no se reutiliza** con `--n-repeats 10`: `validate_meta` compara todas las claves del `meta` y rechaza el cambio de `n_repeats`. Empieza con un directorio de escenario limpio.
- **No se recorta** el catálogo de 15 métodos, ni la muestra de 50 000, ni los mecanismos/tasas, ni se reactiva Optuna por repetición. El recorte se aplica escenario a escenario y se anota en `experiment.log` y en el informe de cierre para que la revisora vea qué escenarios tienen 10 y cuáles 30.

## 6. Comprobaciones de coste antes de aceptar la corrida

- `--dry-run` lista los 13 escenarios y sale 0 sin tocar dataset, GPU, lock ni `results_v2/`.
- `--smoke` completa 1 repetición sintética sin artefactos.
- `--resume` con `Checkpoint` por escenario (`results_v2/<id>/checkpoint_repetitions.jsonl`) hace que una interrupción **no repita** repeticiones ya medidas: el coste perdido es como máximo la repetición en curso.
- `export_results.py` sólo lee los checkpoints y es idempotente; exige registros y los 13 escenarios (sin CSV parcial silencioso; `--allow-partial` es para fixtures). El CSV y las figuras se producen en la máquina destino.
