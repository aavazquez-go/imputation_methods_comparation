"""Generación de ausencias sintéticas para el benchmark de la revisión 02.

Esquemas del benchmark OLA (§2.3, ``docs/149_PDFsam_978-3-031-77941-1.pdf``):
  * MCAR: Bernoulli por característica [19], completado hasta la tasa exacta.
  * MAR: variable causante elegida al azar; categorías por frecuencia o valores
    bajos si es continua; la tasa se reparte entre las ``p-1`` variables [5].
  * MNAR: división en dos mitades por la mediana (o muestreo aleatorio para
    categóricas), una mitad amputada; **no admite tasas > 50 %** [20].
  * SME: mecanismo informativo PYME (ver ``SME_RULE``), ruling del controlador.

Todos los mecanismos siguen un patrón **no monótono** (la falta de respuesta
puede ocurrir en cualquier registro y variable) y usan generadores
``np.random.default_rng`` derivados de ``seed``: nunca ``np.random.seed``.
"""

from dataclasses import dataclass
from itertools import zip_longest
import re

import numpy as np

MECHANISMS = ("MCAR", "MAR", "MNAR", "SME")
MNAR_MAX_RATE = 0.5
NUMERIC = "numeric"
DUMMY = "dummy"

# Regla del mecanismo PYME, expuesta en el ``meta`` del escenario SME.
# Es JSON-serializable: se guarda tal cual en el checkpoint por escenario.
SME_RULE = {
    "name": "SME: ausencia informativa de ratios F* condicionada a covariantes observadas",
    "targets": "ratios F* (financieras) y resto de columnas no covariantes",
    "covariates": {
        "tamano_antiguedad": "N* numéricas; valores bajos => más ausencia",
        "sector_solvencia_obligacion_reporte": "dummies 0/1",
    },
    "score": (
        "p_ij = sigmoid((z_i . w)/sqrt(k) + b_j + eps_ij); "
        "z = covariantes estandarizadas (solo columnas observadas), "
        "w = -1 para N* (tamaño/antigüedad) y +0.5 para dummies, "
        "b_j = 1 si j es ratio F* y 0 si no, "
        "eps_ij ~ N(0, 0.25^2) de default_rng(seed)"
    ),
    "calibration": (
        "cuantil 1-k/N_objetivo de p_ij: se amputan exactamente "
        "k = round(rate*n*p) celdas, con desempate reproducible en el umbral"
    ),
    "never_uses_hidden_value": True,
    "references": ["DiZio2016Estimation", "Luzi2013Estimating", "Sudrajat2025CNGAIN"],
}


@dataclass(frozen=True)
class FeatureTypes:
    """Nombres y tipo (numérica/dummy) de las columnas de ``X``.

    Se construye desde ``df.columns`` para no perderlos en ``df.values``:
    Task 8 los usa para MAE por tipo y Error Rate en categóricas.
    """

    names: tuple[str, ...]
    kinds: tuple[str, ...]

    @classmethod
    def from_columns(cls, columns):
        """``N*``/``F*`` son numéricas (33 en el dataset); el resto, dummies (24)."""
        names = tuple(str(c) for c in columns)
        kinds = tuple(NUMERIC if re.match(r"^[NF]\d", n) else DUMMY for n in names)
        return cls(names, kinds)

    def __len__(self):
        return len(self.names)

    @property
    def numeric_indices(self):
        return tuple(i for i, k in enumerate(self.kinds) if k == NUMERIC)

    @property
    def dummy_indices(self):
        return tuple(i for i, k in enumerate(self.kinds) if k == DUMMY)

    def is_ratio(self, j):
        return self.kinds[j] == NUMERIC and self.names[j].startswith("F")


def ampute(X, mechanism, rate, seed, feature_types=None):
    """Devuelve ``(X_missing, mask)`` con exactamente ``round(rate*X.size)`` NaN.

    Args:
        X: array/DataFrame completo (``n`` filas, ``p`` columnas).
        mechanism: ``MCAR``, ``MAR``, ``MNAR`` o ``SME``.
        rate: proporción de celdas ausentes (``0 < rate <= 1``; MNAR hasta 0.5).
        seed: semilla del generador derivado (distinta en train y test).
        feature_types: ``FeatureTypes`` con nombres/tipos de las ``p`` columnas.
    """
    A = np.asarray(X, dtype=float)
    if A.ndim != 2 or A.size == 0:
        raise ValueError("X debe ser una matriz 2-D no vacía")
    mechanism = str(mechanism).upper()
    if mechanism not in MECHANISMS:
        raise ValueError(f"Mecanismo desconocido: {mechanism}. Válidos: {MECHANISMS}")
    if not 0 < rate <= 1:
        raise ValueError(f"Tasa inválida: {rate} (debe estar en (0, 1])")
    if mechanism == "MNAR" and rate > MNAR_MAX_RATE:
        raise ValueError(f"MNAR no admite tasas > 50 % (rate={rate}): [20] divide "
                         "cada variable en dos mitades y amputa solo una")
    types = _coerce_types(A, feature_types)
    if np.isnan(A).any():
        raise ValueError("X debe estar completo: las ausencias las genera ampute")

    k = int(round(rate * A.size))  # tasa exacta sobre TODAS las celdas
    rng = np.random.default_rng(seed)
    if mechanism == "MCAR":
        mask = _mcar(A, rate, k, rng)
    elif mechanism == "MAR":
        mask = _mar(A, k, rng, types)
    elif mechanism == "MNAR":
        mask = _mnar(A, k, rng, types)
    else:
        mask = _sme(A, rate, k, rng, types)

    X_missing = A.copy()
    X_missing[mask] = np.nan
    if hasattr(X, "columns") and hasattr(X, "where"):
        return X.where(~mask, np.nan), mask
    return X_missing, mask


def _coerce_types(A, feature_types):
    p = A.shape[1]
    if feature_types is None:
        return FeatureTypes.from_columns([f"N{i}" for i in range(p)])
    if len(feature_types) != p:
        raise ValueError(
            f"feature_types tiene {len(feature_types)} columnas y X tiene {p}"
        )
    return feature_types


def _allocate(k, caps):
    """Reparte ``k`` celdas entre columnas con capacidades ``caps``."""
    counts = [min(k // len(caps), int(c)) for c in caps]
    rest = k - sum(counts)
    for j, cap in enumerate(caps):
        while rest > 0 and counts[j] < cap:
            counts[j] += 1
            rest -= 1
    if rest:
        raise ValueError(f"Tasa no alcanzable: faltan {rest} celdas objetivo")
    return counts


def _mcar(A, rate, k, rng):
    """[19] Bernoulli por característica, repetido/completado hasta la tasa."""
    mask = rng.random(A.shape) < rate
    flat = mask.ravel()
    current = int(mask.sum())
    if current < k:
        flat[rng.choice(np.flatnonzero(~flat), size=k - current, replace=False)] = True
    elif current > k:
        flat[rng.choice(np.flatnonzero(flat), size=current - k, replace=False)] = False
    return mask


def _mar(A, k, rng, types):
    """[5] Variable causante al azar; ausencias en las otras ``p-1``."""
    n, p = A.shape
    if p < 2:
        raise ValueError("MAR requiere al menos 2 columnas (una causante)")
    cause = int(rng.integers(0, p))
    values = A[:, cause]
    if types.kinds[cause] == NUMERIC:
        order = np.argsort(values, kind="stable")  # valores más bajos primero
    else:
        vals, counts = np.unique(values, return_counts=True)
        by_frequency = np.argsort(counts, kind="stable")  # categorías menos comunes
        order = np.concatenate(
            [rng.permutation(np.flatnonzero(values == vals[c])) for c in by_frequency]
        ).astype(int)

    targets = [j for j in range(p) if j != cause]
    per_column = _allocate(k, [n] * len(targets))
    mask = np.zeros(A.shape, dtype=bool)
    for j, kj in zip(targets, per_column):
        # Mismo conjunto de riesgo (valores bajos/categorías raras), columnas
        # distintas: patrón no monótono y tasa ajustada entre p-1 variables.
        pool = order[:min(n, max(kj, 2 * kj))]
        mask[rng.choice(pool, size=kj, replace=False), j] = True
    return mask


def _mnar(A, k, rng, types):
    """[20] Dos mitades por la mediana; una de ellas amputada."""
    n, p = A.shape
    halves = []
    for j in range(p):
        if types.kinds[j] == NUMERIC:
            order = np.argsort(A[:, j], kind="stable")
        else:
            order = rng.permutation(n)  # categóricas: muestreo aleatorio por grupo
        low, high = order[:n // 2], order[n // 2:]
        halves.append(low if rng.integers(0, 2) == 0 else high)
    mask = np.zeros(A.shape, dtype=bool)
    for j, (half, kj) in enumerate(zip(halves, _allocate(k, [len(h) for h in halves]))):
        mask[rng.choice(half, size=kj, replace=False), j] = True
    return mask


def sme_covariate_indices(feature_types, rate, n_rows, n_cols):
    """Covariantes del dominio que nunca se ocultan (siempre observadas).

    Se reservan como máximo ``p - ceil(k/n)`` columnas para que queden
    suficientes celdas objetivo y la tasa pedida sea alcanzable (20-50 %).
    Se intercalan roles: tamaño/antigüedad (``N*``) y
    sector/solvencia/obligación de reporte (dummies).
    """
    k = int(round(rate * n_rows * n_cols))
    numeric = [j for j in feature_types.numeric_indices if not feature_types.is_ratio(j)]
    dummies = list(feature_types.dummy_indices)
    pool = [j for pair in zip_longest(numeric, dummies) for j in pair if j is not None]
    max_covariates = max(0, n_cols - int(np.ceil(k / n_rows)))
    return tuple(pool[:min(len(pool), max_covariates)])


def _sme(A, rate, k, rng, types):
    """Mecanismo PYME: puntuación logística sobre covariantes + cuantil."""
    n, p = A.shape
    cov = list(sme_covariate_indices(types, rate, n, p))
    targets = [j for j in range(p) if j not in cov]
    if k > n * len(targets):
        raise ValueError(f"Tasa SME no alcanzable con {len(targets)} columnas objetivo")

    # Puntuación SOLO con covariantes observadas: jamás el valor a ocultar.
    if cov:
        C = A[:, cov]
        scale = C.std(axis=0)
        scale[scale == 0] = 1.0
        z = (C - C.mean(axis=0)) / scale
        w = np.array([-1.0 if types.kinds[j] == NUMERIC else 0.5 for j in cov])
        row_logit = z @ (w / np.sqrt(len(cov)))
    else:
        row_logit = np.zeros(n)
    bias = np.array([1.0 if types.is_ratio(j) else 0.0 for j in targets])
    scores = 1.0 / (1.0 + np.exp(
        -(row_logit[:, None] + bias[None, :] + rng.normal(0, 0.25, size=(n, len(targets))))
    ))

    # Calibración por cuantil: umbral que deja k celdas, con desempate reproducible.
    threshold = np.quantile(scores, 1 - k / scores.size)
    mask = np.zeros(A.shape, dtype=bool)
    mask[:, targets] = scores > threshold
    missing = k - int(mask.sum())
    if missing > 0:
        ties = np.argwhere((scores > 0) & (np.abs(scores - threshold) < 1e-15))
        chosen = rng.choice(len(ties), size=min(missing, len(ties)), replace=False)
        mask[ties[chosen, 0], np.array(targets)[ties[chosen, 1]]] = True
    return mask
