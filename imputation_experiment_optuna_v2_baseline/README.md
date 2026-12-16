# Línea base v2 (revisión 02) — archivo inmutable

Instantánea de los resultados de las **5 repeticiones** del experimento
`imputation_experiment_optuna.py` en el HEAD `cdfa666`, rama
`review-02-benchmark`. Se archiva **antes** de que la Task 5 cambie el `meta`
del checkpoint y de que se ejecute la nueva matriz de escenarios en la máquina
destino.

**Regla: estos ficheros no se modifican, no se reescriben ni se usan como
checkpoint de entrada de ningún experimento.** El modo sólo lectura (`0444`)
de este checkout es **protección local**: git sólo versiona el bit de
ejecución (`new file mode 100644`), así que en un clon los ficheros serán
escribibles (`0644`). La garantía que sí viaja con git es la comprobación de
hashes `verify_baseline.py` (abajo), que debe pasarse en la máquina destino
antes de comparar; cualquier comparación se hace leyéndolos, sin añadir
registros. El checkpoint original
`imputation_experiment_optuna/checkpoint_repetitions.jsonl` permanece intacto.

## Contenido

| Fichero | sha256 |
|---|---|
| `checkpoint_repetitions.jsonl` | `51adf69f91f084cf7f2911024a565b7e0e4e1792741dd1d5847820a01f911441` |
| `results_repeated_holdout.csv` | `ca65d1ab57faa8ab3e7bda817b4513a20d8d2c9ce6a50082bfb228f5f61c332e` |
| `results_by_repeat.csv` | `01493ea0601d439b56bfff762ccad63fd7de3442ed533483e61e2281cc6691a9` |

Verificación automatizada (viaja con git, funciona en el clon de destino):

```bash
.venv/bin/python verify_baseline.py
```

También `sha256sum <fichero>` contra esta tabla, o `cmp` con los originales de
`imputation_experiment_optuna/` cuando existan en la misma máquina.

## Metadatos de la corrida

```
{"random_state": 42, "n_repeats": 5, "n_trials_optuna": 20,
 "missing_rate": 0.2, "test_size": 0.3, "inner_cv_splits": 5,
 "tune_methods": ["miss_forest", "mice_hgb", "soft_impute", "gain"]}
```

Semillas por repetición (`default_rng(42)`):
`89250953, 773956048, 654571518, 438878439, 433015235`.
Mecanismo: **MCAR**; 7 métodos (`mean`, `median`, `most_frequent`, `mice_hgb`,
`miss_forest`, `gain`, `soft_impute`); coste observado ≈39 h (≈9–13 h/rep).
Dataset: `datasets/df_encoded.csv`, sha256
`3ed6e837aa4701eb876c6fe5e314aa5a9feac19dfa43a5127ea7f0cfb60f2aa7`.

El inventario completo del estado inicial está en
`docs/estado_inicial_revision02.md`; la guía vigente de ejecución será
`GUIA_EJECUCION_REVISION02.md`.
