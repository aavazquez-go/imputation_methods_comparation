# Importar librerías necesarias
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer, KNNImputer
# from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    cross_val_score, 
    StratifiedKFold, 
    KFold, 
    train_test_split
)
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import BayesianRidge
import copy
import time
import missingness
from experiment_config import RESULT_METRICS

# Intentar importar Optuna
try:
    import optuna
    OPTUNA_AVAILABLE = True
except Exception as e:
    print(f'Optuna no disponible: {e}')
    OPTUNA_AVAILABLE = False

# Colores del tema editorial
COLORS = {
    'primary': '#2C5530',      # Verde bosque profundo
    'secondary': '#F5F5DC',    # Beige suave
    'accent': '#8B4513',       # Marrón tierra
    'light_green': '#90EE90',  # Verde claro
    'warm_brown': '#D2B48C'    # Marrón cálido
}

# Task 8: los 3 modelos Torch tienen fit/transform separados (entrenan en
# train y aplican en test), luego NO son transductivos. Se corrige la marca del
# catálogo sin rehacerlo: así evaluate_imputation_method,
# _evaluate_imputation_on_data y tune_with_optuna no abren rutas de fuga.
# Transductivos quedan solo los que ajustan e imputan la misma matriz.
# Catálogo de los 15 métodos de la revisión 02 (Global Constraints del plan).
# RandomForest/Bagging con árboles = miss_forest; DAE/VAE = autoencoder;
# mean/most_frequent plegados en mean_mode; sin median (C41).
METHOD_REGISTRY = {
    'mean_mode':     {'family': 'baseline',   'transductive': False},
    'hotdeck_knn':   {'family': 'baseline',   'transductive': False},
    'decision_tree': {'family': 'tree',       'transductive': False},
    'svm':           {'family': 'svm',        'transductive': False},
    'mlp':           {'family': 'neural',     'transductive': False},
    'miss_forest':   {'family': 'forest',     'transductive': True},
    'bagging_svm':   {'family': 'bagging',    'transductive': False},
    'bagging_mlp':   {'family': 'bagging',    'transductive': False},
    'boosting':      {'family': 'boosting',   'transductive': False},
    'mice':          {'family': 'iterative',  'transductive': False},
    'soft_impute':   {'family': 'matrix',     'transductive': True},
    'gain':          {'family': 'generative', 'transductive': True},
    'autoencoder':   {'family': 'deep',       'transductive': False},
    'transformer':   {'family': 'deep',       'transductive': False},
    'tabnet':        {'family': 'deep',       'transductive': False},
}

EXPECTED_METHODS = frozenset(METHOD_REGISTRY)

# Sentido de las métricas: r2 es la única en la que «mayor es mejor»;
# el resto se minimiza (incluidos los dos tiempos).
HIGHER_IS_BETTER = frozenset({'r2'})


def _finite_values(values):
    """Valores finitos de una serie con NaN/None (métricas sin celdas)."""
    out = []
    for v in values:
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            out.append(f)
    return out


def empty_result(fit_time=np.nan, impute_time=np.nan):
    """Resultado con el esquema completo: NaN = métrica no medible (SME_20)."""
    result = {key: np.nan for key in RESULT_METRICS}
    result['fit_time'] = fit_time
    result['impute_time'] = impute_time
    return result


def stratified_sample_indices(X, feature_types, size=50000, seed=42):
    """Índices de una muestra estratificada de ``size`` tuplas completas (Task 10).

    Estrato = sector de la PYME, es decir el grupo de dummies ``N3_*`` de
    ``FeatureTypes``: se conserva su proporción en la submuestra de 50 000
    (ruling del presupuesto), en vez del muestreo uniforme anterior. Sin
    dummies de sector (datos sintéticos de tests/``--smoke``) degrada con aviso
    a muestreo aleatorio simple con ``default_rng(seed)``.
    """
    n = X.shape[0]
    size = min(int(size), n)
    if size == n:
        return np.arange(n)
    sector = ([j for j, name in enumerate(feature_types.names)
               if name.startswith('N3_')] if feature_types is not None else [])
    if not sector:
        print('[AVISO] sin dummies N3_* para estratificar: muestra aleatoria simple')
        return np.random.default_rng(seed).choice(n, size=size, replace=False)
    labels = np.asarray(X)[:, sector].argmax(axis=1)
    try:
        sample, _ = train_test_split(np.arange(n), train_size=size,
                                     stratify=labels, random_state=seed)
        return sample
    except ValueError as exc:
        print(f'[AVISO] no se pudo estratificar ({exc}): muestra aleatoria simple')
        return np.random.default_rng(seed).choice(n, size=size, replace=False)

# Sustituye las antiguas comprobaciones isinstance()/listas hardcodeadas.
# Task 8 elimina las ramas por transductividad de los caminos de evaluación
# (todos ajustan en train y aplican en validación/test); el catálogo queda
# como descriptor de los métodos que ajustan e imputan la misma matriz.
TRANSDUCTIVE_METHODS = frozenset(
    name for name, spec in METHOD_REGISTRY.items() if spec['transductive']
)
# Sólo estas 4 familias tuneadas heredadas de la línea base; el resto de la
# matriz usa OLA_CONFIG fijo para no depender de Optuna (ruling de Task 10).
TUNE_METHODS = ('miss_forest', 'mice', 'soft_impute', 'gain')

# Configuración por defecto del benchmark OLA: k=5 con distancia Euclidiana,
# MICE RF 10 iteraciones y AE de 2 capas con θ=1,75, latente θ²·pₜ = p,
# AdamW lr=0,01, wd=0,01 y early stopping de 10. Es la configuración de toda
# la matriz cuando no se tunnea (Task 10).
OLA_CONFIG = {
    'k': 5,
    'knn_metric': 'nan_euclidean',
    'mice_rf_max_iter': 10,
    'mice_max_iter': 10,
    'ae_layers': 2,
    'ae_theta': 1.75,
    'ae_variant': 'dae',           # 'dae' | 'vae' (DAE/VAE = autoencoder)
    'ae_optimizer': 'AdamW',
    'ae_lr': 0.01,
    'ae_weight_decay': 0.01,
    'ae_early_stopping': 10,
    'ae_epochs': 50,
    'transformer_nhead': 4,        # atención multi-cabeza sobre p tokens
    'tabnet_n_d': 8,
    'tabnet_n_a': 8,
    'tabnet_n_steps': 3,
    # Mini-lote de los 3 modelos Torch (fit y transform). No colisiona con
    # `batch_size` de GAIN; 512 limita la máscara de atención del transformer a
    # 512·nhead·p² floats (~27 MiB con nhead=4, p=57) en vez de ~1,8 GiB.
    'torch_batch_size': 512,
    'device': 'auto',
}

_DEEP_DEFAULTS = {
    'layers': OLA_CONFIG['ae_layers'],
    'theta': OLA_CONFIG['ae_theta'],
    'variant': OLA_CONFIG['ae_variant'],
    'epochs': OLA_CONFIG['ae_epochs'],
    'lr': OLA_CONFIG['ae_lr'],
    'weight_decay': OLA_CONFIG['ae_weight_decay'],
    'early_stopping': OLA_CONFIG['ae_early_stopping'],
    'nhead': OLA_CONFIG['transformer_nhead'],
    'tabnet_n_d': OLA_CONFIG['tabnet_n_d'],
    'tabnet_n_a': OLA_CONFIG['tabnet_n_a'],
    'tabnet_n_steps': OLA_CONFIG['tabnet_n_steps'],
    'torch_batch_size': OLA_CONFIG['torch_batch_size'],
    'device': OLA_CONFIG['device'],
}

# Parámetros por método usados por _build_imputer_with_params y por
# tune_with_optuna cuando Optuna no está disponible.
DEFAULT_PARAMS = {
    'mean_mode': {},
    'hotdeck_knn': {'k': OLA_CONFIG['k']},
    'decision_tree': {'max_depth': 6, 'max_iter': 3},
    'svm': {'C': 1.0, 'max_iter': 3},
    'mlp': {'hidden_layer_sizes': (64,), 'mlp_max_iter': 200, 'max_iter': 3},
    'miss_forest': {'n_estimators': 30, 'max_iter': OLA_CONFIG['mice_rf_max_iter'], 'n_jobs': 2},
    'bagging_svm': {'n_estimators': 10, 'C': 1.0, 'max_iter': 3},
    'bagging_mlp': {'n_estimators': 5, 'mlp_max_iter': 100, 'max_iter': 2},
    'boosting': {'n_estimators': 100, 'learning_rate': 0.1, 'max_iter': 3},
    'mice': {'max_iter': 3, 'sample_posterior': False, 'n_nearest_features': None},
    'soft_impute': {'max_iters': 100, 'threshold': 1e-3},
    'gain': {'epochs': 100, 'batch_size': 256, 'hint_rate': 0.9, 'alpha': 100, 'lr': 1e-3},
    'autoencoder': dict(_DEEP_DEFAULTS),
    'transformer': dict(_DEEP_DEFAULTS),
    'tabnet': dict(_DEEP_DEFAULTS),
}

# Espacios de búsqueda por método para el objective() de tune_with_optuna.
# Cada entrada es (nombre, tipo de suggest, args extra, kwargs).
_DEEP_SPACE = (
    ('lr', 'float', (1e-3, 1e-1), {'log': True}),
    ('weight_decay', 'float', (1e-4, 1e-1), {'log': True}),
    ('epochs', 'int', (10, 100), {}),
)
SEARCH_SPACES = {
    'mean_mode': (),
    'hotdeck_knn': (),
    'decision_tree': (('max_depth', 'int', (2, 12), {}),
                      ('max_iter', 'int', (2, 5), {})),
    'svm': (('C', 'float', (0.1, 10.0), {'log': True}),
            ('max_iter', 'int', (2, 5), {})),
    'mlp': (('hidden_layer_sizes', 'categorical', ([(32,), (64,), (64, 32)],), {}),
            ('mlp_max_iter', 'int', (50, 300), {}),
            ('max_iter', 'int', (2, 5), {})),
    'miss_forest': (('n_estimators', 'int', (10, 100), {}),
                    ('max_iter', 'int', (2, OLA_CONFIG['mice_rf_max_iter']), {})),
    'bagging_svm': (('n_estimators', 'int', (5, 20), {}),
                    ('C', 'float', (0.1, 10.0), {'log': True}),
                    ('max_iter', 'int', (2, 5), {})),
    'bagging_mlp': (('n_estimators', 'int', (3, 10), {}),
                    ('mlp_max_iter', 'int', (50, 200), {}),
                    ('max_iter', 'int', (2, 5), {})),
    'boosting': (('n_estimators', 'int', (50, 300), {}),
                 ('learning_rate', 'float', (0.01, 0.3), {'log': True}),
                 ('max_iter', 'int', (2, 5), {})),
    'mice': (('max_iter', 'int', (2, 10), {}),
             ('sample_posterior', 'categorical', ([False, True],), {}),
             ('n_nearest_features', 'categorical', ([None, 2, 3, 5],), {})),
    'soft_impute': (('max_iters', 'int', (10, 150), {}),
                    ('threshold', 'float', (1e-4, 1e-2), {'log': True})),
    'gain': (('epochs', 'int', (20, 150), {}),
             ('batch_size', 'categorical', ([64, 128, 256, 512],), {}),
             ('hint_rate', 'float', (0.7, 0.95), {}),
             ('alpha', 'float', (10, 200), {}),
             ('lr', 'float', (1e-4, 1e-2), {'log': True})),
    'autoencoder': _DEEP_SPACE + (('variant', 'categorical', (['dae', 'vae'],), {}),),
    'transformer': _DEEP_SPACE + (('nhead', 'categorical', ([2, 4, 8],), {}),),
    'tabnet': _DEEP_SPACE + (('tabnet_n_steps', 'int', (2, 5), {}),),
}


def is_transductive(method_name=None, imputer=None):
    """Consulta el catálogo por nombre o la marca ``transductive`` de la instancia."""
    if method_name is not None:
        return str(method_name).lower() in TRANSDUCTIVE_METHODS
    return bool(getattr(imputer, 'transductive', False))


def ae_latent_dim(n_features, theta=OLA_CONFIG['ae_theta']):
    """Cuello de botella del autoencoder del OLA: pₜ = p/θ², tal que θ²·pₜ = p."""
    return max(1, int(n_features / theta ** 2))


def transformer_token_count(n_features):
    """Un token por variable (p tokens), no una secuencia de un único token."""
    return n_features


def transformer_nhead(d_model, max_heads=OLA_CONFIG['transformer_nhead']):
    """Mayor divisor de d_model <= max_heads (atención multi-cabeza válida)."""
    for heads in range(min(max_heads, d_model), 0, -1):
        if d_model % heads == 0:
            return heads
    return 1


def transformer_d_model(n_features, nhead):
    """d_model múltiplo de nhead, como exige nn.TransformerEncoderLayer."""
    nhead = max(1, nhead)
    return max(nhead, int(np.ceil(n_features / nhead)) * nhead)


def transformer_attention_mask(observed, nhead):
    """Máscara (N·nhead, p, p) con -inf en las CLAVES de variables ausentes.

    Las consultas de todas las variables siguen activas (hay que imputarlas),
    pero ninguna consulta atiende a una variable cuyo valor falta.
    """
    observed = np.asarray(observed, dtype=bool)
    n_samples, p = observed.shape
    mask = np.zeros((n_samples * nhead, p, p), dtype=np.float32)
    for i in range(n_samples):
        missing_keys = ~observed[i]
        mask[i * nhead:(i + 1) * nhead, :, missing_keys] = -np.inf
    return mask


def torch_row_batches(n_rows, batch_size):
    """Particiones contiguas ``(start, stop)`` de hasta ``batch_size`` filas.

    Se usa en ``transform`` (también admite lotes de 1 fila sin problema).
    """
    n_rows = int(n_rows)
    batch_size = max(1, int(batch_size))
    return [(start, min(start + batch_size, n_rows))
            for start in range(0, n_rows, batch_size)]


def torch_training_batches(n_rows, batch_size, rng=None):
    """Índices permutados por época en lotes de hasta ``batch_size`` filas.

    Evita un lote final de tamaño 1 (BatchNorm de TabNet): en vez de dejar un
    resto de 1 fila (que se descartaría o fusionaría superando el límite) se
    reparte el total en ``ceil(n_rows / batch_size)`` lotes casi iguales, todos
    ``<= batch_size`` y sin perder ninguna fila. Con ``batch_size >= 3`` ningún
    lote queda de 1 fila salvo que el conjunto completo tenga 1 fila (casos
    degenerados de ``batch_size <= 2`` no se pueden evitar). El orden es
    reproducible con ``rng``.
    """
    n_rows = int(n_rows)
    batch_size = max(1, int(batch_size))
    if n_rows <= 0:
        return []
    indices = np.arange(n_rows)
    if rng is not None:
        rng.shuffle(indices)
    n_batches = (n_rows + batch_size - 1) // batch_size
    base, extra = divmod(n_rows, n_batches)
    batches, start = [], 0
    for i in range(n_batches):
        size = base + (1 if i < extra else 0)
        batches.append(indices[start:start + size])
        start += size
    return batches


def import_torch_stack():
    """Importa de forma DIFERIDA y con guardas el stack de los métodos deep.

    Devuelve {'torch', 'pl', 'tabnet'}: torch (obligatorio), LightningModule de
    pytorch-lightning y TabNetNoEmbeddings de pytorch-tabnet. Aquí no están
    instalados → None, y los 3 métodos deep se degradan con aviso explícito;
    en la máquina destino (requeriments.txt instalado) sí cambian lo que corre.

    La precarga a nivel de módulo (abajo, antes de TensorFlow) debe sobrevivir
    a un stack PARCIALMENTE instalado en destino: además de ``ImportError`` se
    capturan ``OSError`` (``.so``/Triton/CUDA que no cargan), ``RuntimeError``
    (CUDA/Triton mal inicializado) y cualquier otra excepción del import. La
    degradación explícita se conserva: se devuelve el dict de ``None`` y
    ``TorchModelImputer.fit`` emite su ``[DEGRADACIÓN]`` al no encontrar torch.
    """
    try:
        import torch
    except Exception as exc:
        print(f'[DEGRADACIÓN] stack torch no disponible '
              f'({type(exc).__name__}: {exc}); los métodos deep no se ejecutan')
        return {'torch': None, 'pl': None, 'tabnet': None}
    stack = {'torch': torch, 'pl': None, 'tabnet': None}
    try:
        import pytorch_lightning as pl
        stack['pl'] = pl
    except Exception as exc:
        print(f'[DEGRADACIÓN] pytorch_lightning no disponible '
              f'({type(exc).__name__}: {exc}); se usa torch.nn.Module')
    try:
        from pytorch_tabnet.tab_network import TabNetNoEmbeddings
        stack['tabnet'] = TabNetNoEmbeddings
    except Exception as exc:
        print(f'[DEGRADACIÓN] pytorch_tabnet no disponible '
              f'({type(exc).__name__}: {exc}); TabNet queda sin arquitectura')
    return stack


def _lightning_base(stack):
    """pytorch-lightning aporta la clase base de los módulos cuando está."""
    if stack['pl'] is not None:
        return stack['pl'].LightningModule
    return stack['torch'].nn.Module


class SafeMinMaxScaler(MinMaxScaler):
    """MinMaxScaler robusto ante columnas constantes en el fold de entrenamiento.

    Si una columna tiene rango 0 en train, MinMaxScaler usa scale_=1 y al transformar
    test/val puede extrapolar fuera de [0,1], produciendo errores enormes en MSE.
    Aquí forzamos esas columnas a 0 en transform/fit_transform.
    """

    def fit(self, X, y=None):
        super().fit(X, y=y)
        self._const_mask = np.isclose(self.data_range_, 0.0)
        return self

    def fit_transform(self, X, y=None):
        Xs = super().fit_transform(X, y=y)
        self._const_mask = np.isclose(self.data_range_, 0.0)
        if np.any(self._const_mask):
            Xs = np.array(Xs, copy=True)
            Xs[:, self._const_mask] = 0.0
        return Xs

    def transform(self, X):
        Xs = super().transform(X)
        const = getattr(self, '_const_mask', None)
        if const is None and hasattr(self, 'data_range_'):
            const = np.isclose(self.data_range_, 0.0)
        if const is not None and np.any(const):
            Xs = np.array(Xs, copy=True)
            Xs[:, const] = 0.0
        return Xs


# Implementación de GAIN (TensorFlow 2.x).
#    Si TensorFlow no está disponible, se usa imputación por la media como fallback.
# Precarga del stack deep ANTES de TensorFlow: con Python 3.13 y TF 2.21,
# pytorch-lightning carga triton._C, que registra opciones llvm::cl; si Triton
# entra DESPUÉS de TF (XLA/MLIR ya registró las suyas) el proceso aborta con
# "Option 'bitcode-mdindex-threshold' registered more than once!" / LLVM ERROR.
# import_torch_stack() se degrada a {'torch': None, ...} sin torch instalado,
# así que el orden de importación es lo único que cambia aquí. clases.py se
# importa antes que TF en imputation_experiment_optuna.py y en la suite: este
# único punto cubre --smoke, --dry-run y la matriz real de la máquina destino.
import_torch_stack()

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers
    TF_AVAILABLE = True
except Exception as e:
    print('TensorFlow no disponible para GAIN:', e)
    TF_AVAILABLE = False

# Clase GAIN para imputación de datos faltantes

class GAIN:
    """Implementación básica de GAIN (Generative Adversarial Imputation Nets).
    Asume entradas normalizadas en [0,1].
    """
    transductive = True  # catálogo TRANSDUCTIVE_METHODS

    def __init__(self, batch_size=128, hint_rate=0.9, alpha=100, epochs=100, lr=1e-3, seed=42):
        self.batch_size = batch_size
        self.hint_rate = hint_rate
        self.alpha = alpha
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        if TF_AVAILABLE:
            tf.random.set_seed(seed)

    def _build_generator(self, dim):
        print(f"\n---------------------")
        print(f"GAIN - Starting Build generator")
        print(f"---------------------")
        inp = layers.Input(shape=(dim*2,))  # concatenated X_tilde and M
        x = layers.Dense(max(64, dim*4), activation='relu')(inp)
        x = layers.Dense(max(32, dim*2), activation='relu')(x)
        out = layers.Dense(dim, activation='sigmoid')(x)
        model = models.Model(inputs=inp, outputs=out)
        return model

    def _build_discriminator(self, dim):
        print(f"\n----------------------------------")
        print(f"GAIN - Starting Build discriminator")
        print(f"----------------------------------")
        inp = layers.Input(shape=(dim*2,))  # concatenated X_hat and hint
        x = layers.Dense(max(64, dim*4), activation='relu')(inp)
        x = layers.Dense(max(32, dim*2), activation='relu')(x)
        out = layers.Dense(dim, activation='sigmoid')(x)  # per-feature prob
        model = models.Model(inputs=inp, outputs=out)
        return model

    def fit(self, X, y=None):
        """Ajusta el generador UNA sola vez, sobre el conjunto de entrenamiento."""
        self.fit_transform(X)
        return self

    def fit_transform(self, data_x):
        """Entrena GAIN sobre ``data_x`` y guarda el modelo para ``transform``."""
        print(f"\n----------------------------")
        print(f"GAIN - Starting fit transform")
        print(f"----------------------------")
        # data_x: numpy array with np.nan for missing entries, values expected in [0,1]
        self.generator_ = None
        col_means = np.nanmean(np.asarray(data_x), axis=0)
        self._col_means_ = np.where(np.isnan(col_means), 0.0, col_means)
        if not TF_AVAILABLE:
            print('TensorFlow no está disponible. Usando imputación por la media como fallback para GAIN.')
            return np.where(np.isnan(data_x), self._col_means_, data_x)

        X = np.asarray(data_x).copy().astype('float32')
        n, d = X.shape
        M = (~np.isnan(X)).astype('float32')

        # Replace NaNs with zeros for initial input (noise will be injected)
        X_filled = np.where(np.isnan(X), 0.0, X).astype('float32')

        gen = self._build_generator(d)
        dis = self._build_discriminator(d)
        gen_opt = optimizers.Adam(self.lr)
        dis_opt = optimizers.Adam(self.lr)

        # --- INICIO DE LA CORRECCIÓN ---
        # Definimos las funciones de pérdida directamente para un control más granular.
        bce = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        mse = tf.keras.losses.MeanSquaredError()
        # --- FIN DE LA CORRECCIÓN ---

        indices = np.arange(n)
        for epoch in range(self.epochs):
            np.random.shuffle(indices)
            for i in range(0, n, self.batch_size):
                mb_idx = indices[i:i+self.batch_size]
                X_mb = X_filled[mb_idx]
                M_mb = M[mb_idx]
                mb_size = X_mb.shape[0]

                Z_mb = np.random.uniform(0, 0.01, size=(mb_size, d)).astype('float32')
                X_tilde = X_mb * M_mb + Z_mb * (1 - M_mb)

                with tf.GradientTape() as dis_tape, tf.GradientTape() as gen_tape:
                    G_input = np.concatenate([X_tilde, M_mb], axis=1)
                    G_sample = gen(G_input, training=True)
                    X_hat = G_sample * (1 - M_mb) + X_mb * M_mb

                    B = np.random.binomial(1, self.hint_rate, size=(mb_size, d)).astype('float32')
                    H_mb = M_mb * B + 0.5 * (1 - B)

                    D_input = np.concatenate([X_hat, H_mb], axis=1)
                    D_prob = dis(D_input, training=True)

                    # --- INICIO DE LA CORRECCIÓN ---
                    # Pérdida del Discriminador: Calculada por elemento y luego promediada.
                    # D_loss ahora se calcula sobre las predicciones D_prob y las etiquetas reales M_mb
                    dis_loss = bce(M_mb, D_prob)

                    # Pérdida Adversaria del Generador:
                    # Queremos que el discriminador crea que los valores imputados son reales (etiqueta 1).
                    # Calculamos la pérdida solo en los valores faltantes (1 - M_mb).
                    gen_adversarial_loss_elem = bce(tf.ones_like(D_prob), D_prob)
                    gen_adversarial_loss = tf.reduce_sum(gen_adversarial_loss_elem * (1 - M_mb)) / (tf.reduce_sum(1 - M_mb) + 1e-8)

                    # Pérdida de Reconstrucción:
                    # Asegura que el generador no se desvíe mucho en los valores observados.
                    recon_loss_elem = mse(X_mb, G_sample)
                    recon_loss = tf.reduce_sum(recon_loss_elem * M_mb) / (tf.reduce_sum(M_mb) + 1e-8)
                    # --- FIN DE LA CORRECCIÓN ---

                    gen_loss = gen_adversarial_loss + self.alpha * recon_loss

                dis_grads = dis_tape.gradient(dis_loss, dis.trainable_variables)
                gen_grads = gen_tape.gradient(gen_loss, gen.trainable_variables)
                dis_opt.apply_gradients(zip(dis_grads, dis.trainable_variables))
                gen_opt.apply_gradients(zip(gen_grads, gen.trainable_variables))

            if (epoch + 1) % max(1, (self.epochs // 10)) == 0 or epoch == 0:
                print(f'Epoch {epoch+1}/{self.epochs} - D_loss: {dis_loss.numpy():.4f} - G_loss: {gen_loss.numpy():.4f}')

        self.generator_ = gen
        return self.transform(X)

    def transform(self, X):
        """Aplica el generador ya ajustado: NO reentrena sobre el test (C30)."""
        if not hasattr(self, 'generator_'):
            raise ValueError('GAIN no está ajustado: llama a fit() o fit_transform() primero.')
        X = np.asarray(X).astype('float32')
        M = (~np.isnan(X)).astype('float32')
        if self.generator_ is None:
            # Degradación sin TF: medias aprendidas en fit, nunca las del test.
            return np.where(np.isnan(X), self._col_means_, X)
        X_filled = np.where(np.isnan(X), 0.0, X).astype('float32')
        Z = np.random.uniform(0, 0.01, size=X.shape).astype('float32')
        X_tilde = X_filled * M + Z * (1 - M)
        G_input = np.concatenate([X_tilde, M], axis=1)
        G = self.generator_(G_input, training=False).numpy()
        imputed = X.copy()
        imputed[np.isnan(imputed)] = G[np.isnan(imputed)]
        return imputed

# Clase SoftImpute personalizada usando SVD
class SoftImputeCustom(BaseEstimator, TransformerMixin):
    """Implementación de SoftImpute usando SVD minimization.
    Compatible con scikit-learn moderno y sin dependencias desactualizadas.
    """
    transductive = True  # catálogo TRANSDUCTIVE_METHODS

    def __init__(self, max_iters=100, threshold=1e-3, verbose=False):
        self.max_iters = max_iters
        self.threshold = threshold
        self.verbose = verbose
        self._col_means = None

    def _impute(self, X):
        """Imputa NaN manteniendo valores observados fijos."""
        X = X.astype(np.float64)
        mask = ~np.isnan(X)

        means = self._col_means
        if means is None:
            means = np.nanmean(X, axis=0)
        means = np.where(np.isnan(means), 0.0, means)

        X_filled = np.where(mask, X, means)

        for iteration in range(self.max_iters):
            X_prev = X_filled.copy()

            try:
                # Descomposición SVD
                U, s, Vt = np.linalg.svd(X_filled, full_matrices=False)

                # Soft thresholding de valores singulares
                s_soft = np.maximum(s - self.threshold, 0)
                X_filled = U @ np.diag(s_soft) @ Vt
            except Exception:
                # Fallback si SVD falla
                pass

            # Restaurar valores observados originales
            X_filled[mask] = X[mask]

            # Verificar convergencia
            diff = np.sum((X_filled - X_prev) ** 2)
            if diff < 1e-10:
                if self.verbose:
                    print(f"SoftImpute converged at iteration {iteration}")
                break

        still_nan = np.isnan(X_filled)
        if np.any(still_nan):
            col_idx = np.where(still_nan)[1]
            X_filled[still_nan] = means[col_idx]

        return X_filled

    def fit_transform(self, X, y=None):
        """Ajusta e imputa simultáneamente."""
        X = X.astype(np.float64)
        self._col_means = np.nanmean(X, axis=0)
        return self._impute(X)

    def fit(self, X, y=None):
        self._col_means = np.nanmean(X.astype(np.float64), axis=0)
        return self

    def transform(self, X):
        if self._col_means is None:
            raise ValueError("SoftImputeCustom no está ajustado: llama a fit() o fit_transform() primero.")
        return self._impute(X)


# Wrapper para MissForest compatible con scikit-learn moderno
class MissForestWrapper(BaseEstimator, TransformerMixin):
    """Wrapper para MissForest que usa RandomForestRegressor directamente.
    Esto evita problemas de compatibilidad con librerías desactualizadas.
    """
    transductive = True  # catálogo TRANSDUCTIVE_METHODS

    def __init__(self, n_estimators=30, max_iter=3, random_state=42, n_jobs=2):
        from sklearn.ensemble import RandomForestRegressor
        self.n_estimators = n_estimators
        self.max_iter = max_iter
        self.random_state = random_state
        self.n_jobs = n_jobs
        self._imputed = None

    def fit_transform(self, X, y=None):
        """Entrena los RF por iteración y los guarda para ``transform``."""
        from sklearn.ensemble import RandomForestRegressor

        X = np.asarray(X).astype(np.float64)
        mask = ~np.isnan(X)

        # Inicialización con medias del TRAIN (nunca se recalculan sobre el test)
        col_means = np.nanmean(X, axis=0)
        self.col_means_ = np.where(np.isnan(col_means), 0.0, col_means)
        X_filled = np.where(mask, X, self.col_means_)
        self.models_ = []  # [(col_idx, other_cols, rf)] por iteración

        for iteration in range(self.max_iter):
            X_prev = X_filled.copy()
            iteration_models = []

            # Entrenar un modelo RF para cada columna con valores faltantes
            cols_with_nan = np.where(~mask.all(axis=0))[0]

            for col_idx in cols_with_nan:
                # Usar otras columnas como predictoras
                other_cols = np.setdiff1d(np.arange(X_filled.shape[1]), [col_idx])

                # Datos de entrenamiento: filas donde esta columna NO es NaN
                train_mask = mask[:, col_idx]

                if train_mask.sum() > 1:  # Al menos 2 observaciones
                    X_train = X_filled[train_mask][:, other_cols]
                    y_train = X[train_mask, col_idx]

                    # Entrenar RF
                    rf = RandomForestRegressor(
                        n_estimators=self.n_estimators,
                        random_state=self.random_state,
                        n_jobs=self.n_jobs,
                        max_depth=10
                    )
                    rf.fit(X_train, y_train)
                    iteration_models.append((col_idx, other_cols, rf))

                    # Imputar valores faltantes en esta columna
                    missing_mask = ~mask[:, col_idx]
                    if missing_mask.sum() > 0:
                        X_pred = X_filled[missing_mask][:, other_cols]
                        X_filled[missing_mask, col_idx] = rf.predict(X_pred)

            self.models_.append(iteration_models)

            # Convergencia
            diff = np.sum((X_filled - X_prev) ** 2)
            if diff < 1e-10:
                break

        return X_filled

    def fit(self, X, y=None):
        """Ajusta los RF una sola vez, con el conjunto de entrenamiento."""
        self.fit_transform(X)
        return self

    def transform(self, X):
        """Aplica los RF ya ajustados: NO reentrena sobre el test (C30)."""
        if not hasattr(self, 'models_'):
            raise ValueError('MissForestWrapper no está ajustado: llama a fit() o fit_transform() primero.')
        X = np.asarray(X).astype(np.float64)
        mask = ~np.isnan(X)
        X_filled = np.where(mask, X, self.col_means_)
        for iteration_models in self.models_:
            for col_idx, other_cols, rf in iteration_models:
                missing_mask = ~mask[:, col_idx]
                if missing_mask.sum() > 0:
                    X_pred = X_filled[missing_mask][:, other_cols]
                    X_filled[missing_mask, col_idx] = rf.predict(X_pred)
        return X_filled


def column_fill_values(X):
    """Media para columnas continuas y moda para dummies 0/1, sin mirar los NaN."""
    X = np.asarray(X, dtype=np.float64)
    fills = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        observed = X[:, j][~np.isnan(X[:, j])]
        if observed.size == 0:
            continue
        if np.all(np.isin(observed, (0.0, 1.0))):
            values, counts = np.unique(observed, return_counts=True)
            fills[j] = values[np.argmax(counts)]
        else:
            fills[j] = observed.mean()
    return fills


class MeanModeImputer(BaseEstimator, TransformerMixin):
    """Línea base única: media/moda plegadas (C18, C21); conserva lo observado."""
    transductive = False

    def fit(self, X, y=None):
        self.fill_values_ = column_fill_values(X)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.where(np.isnan(X), self.fill_values_, X)


class SampleWeightFreeMLPRegressor(MLPRegressor):
    """``MLPRegressor`` cuyo ``fit(X, y)`` NO expone ``sample_weight``.

    Causa del fallo en sklearn 1.9.1: ``BaseBagging`` detecta si el estimador
    base consume ``sample_weight`` y, en tal caso, hace el bootstrap pasando
    pesos de frecuencia (``np.bincount`` de los índices sorteados: ~37 % de
    filas con peso 0) en vez de reindexar X/y. ``MLPRegressor`` divide por los
    pesos de CADA mini-lote en ``squared_loss`` (``np.average(...,
    weights=sample_weight)``); si el lote final (p. ej. ``n_samples % 200``)
    cae entero en filas con peso 0, numpy lanza
    ``ZeroDivisionError: Weights sum to zero, can't be normalized``.

    Al ocultar ``sample_weight`` de la firma de ``fit``, ``BaggingRegressor``
    vuelve a la ruta estándar de bootstrap por indexado de filas (semántica
    equivalente y determinista con ``random_state``), y ``MLPRegressor``
    entrena sin pesos de muestra: el fallo numérico desaparece.
    """

    def fit(self, X, y):
        return super().fit(X, y)


_TORCH_DEVICE_WARNED = False


def _warn_driver_insufficient(exc):
    """Un único aviso de degradación por proceso (se llama por método y repetición)."""
    global _TORCH_DEVICE_WARNED
    if _TORCH_DEVICE_WARNED:
        return
    _TORCH_DEVICE_WARNED = True
    print(f'[DEGRADACIÓN] driver NVIDIA insuficiente para la versión CUDA de '
          f'torch ({type(exc).__name__}: {exc}); autoencoder/transformer/'
          'tabnet usan CPU explícito. Ver GUIA_EJECUCION_REVISION02.md §8 '
          '(modo driver 550).')


def _cuda_initializes(torch):
    """``cuda.is_available()`` no basta: con driver 550 da True y el init falla.

    Se valida con ``torch.cuda.init()`` y un tensor mínimo en CUDA; cualquier
    fallo de inicialización (driver viejo, CUDA/Triton roto) degrada a CPU con
    un único aviso, en vez de reventar en ``.to(self.device_)``.
    """
    try:
        if not torch.cuda.is_available():
            return False
        init = getattr(torch.cuda, 'init', None)
        if init is not None:
            init()
        zeros = getattr(torch, 'zeros', None)
        if zeros is not None:
            zeros(1, device='cuda')
        return True
    except Exception as exc:  # RuntimeError (driver), OSError (.so), etc.
        _warn_driver_insufficient(exc)
        return False


def resolve_torch_device(device=None, stack=None):
    """Dispositivo explícito para los modelos Torch (importación diferida).

    No toca ``tf.config.experimental.set_memory_growth``: la configuración de
    TensorFlow vive en imputation_experiment_optuna.py. Devuelve None si torch
    no está instalado, para que el adaptador degrade con aviso explícito (esta
    máquina no tiene GPU ni las dependencias pesadas). Para ``auto`` y para un
    device ``cuda`` explícito se comprueba que CUDA INICIALIZA de verdad; si
    el driver es insuficiente (rama 550 / CUDA 12.4 frente a torch cu132), se
    devuelve ``'cpu'`` con un único ``[DEGRADACIÓN]`` por proceso. Un device
    explícito distinto de cuda (p. ej. ``'cpu'``) se respeta sin sondeo.
    """
    stack = stack if stack is not None else import_torch_stack()
    torch = stack['torch']
    if torch is None:
        return None
    device = device or OLA_CONFIG['device']
    if device != 'auto' and not str(device).startswith('cuda'):
        return device
    if _cuda_initializes(torch):
        return 'cuda' if device == 'auto' else device
    return 'cpu'


def _release_torch_cuda_cache(stack=None):
    """Vacía la caché de CUDA al terminar un método si hay torch+CUDA.

    Usa ``sys.modules`` por defecto (o un ``stack`` explícito) para no forzar
    una importación tardía de torch después de TensorFlow ni emitir avisos de
    degradación en los tests. Sin torch o sin CUDA es un no-op inocuo.
    """
    try:
        torch = stack.get('torch') if stack is not None else sys.modules.get('torch')
        if torch is None:
            return False
        cuda = getattr(torch, 'cuda', None)
        if cuda is None:
            return False
        empty_cache = getattr(cuda, 'empty_cache', None)
        if not callable(empty_cache):
            return False
        is_available = getattr(cuda, 'is_available', None)
        if callable(is_available) and not is_available():
            return False
        empty_cache()
        return True
    except Exception:
        return False


class TorchModelImputer(BaseEstimator, TransformerMixin):
    """Base de autoencoder/transformer/tabnet: entrenamiento en Torch con
    AdamW (lr, weight_decay) y early stopping de la OLA_CONFIG.

    ``import_torch_stack`` se invoca dentro de fit(): el módulo y el catálogo
    de 15 métodos se pueden importar sin GPU ni dataset real. Sin torch se usa
    el relleno por media/moda por columna, una DEGRADACIÓN documentada (NO es
    el método); la instalación y la GPU se verifican en destino (Task 10).

    ``fit`` y ``transform`` procesan por mini-lotes de ``torch_batch_size``
    filas: ``_forward`` recibe sólo el lote y genera máscaras/activaciones
    acotadas a ese lote (evita el OOM del transformer, cuya máscara completa
    ``(B·nhead, p, p)`` ocupaba ~1,8 GiB con B=35 000, nhead=4, p=57).
    """
    transductive = False  # Task 8: fit/transform separados, sin fuga en test
    family = 'deep'

    def __init__(self, layers=2, theta=1.75, epochs=50,
                 lr=0.01, weight_decay=0.01, early_stopping=10,
                 seed=42, device=None, variant='dae', nhead=4,
                 tabnet_n_d=8, tabnet_n_a=8, tabnet_n_steps=3,
                 torch_batch_size=512):
        self.layers = layers
        self.theta = theta
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.early_stopping = early_stopping
        self.seed = seed
        self.device = device
        self.variant = variant
        self.nhead = nhead
        self.tabnet_n_d = tabnet_n_d
        self.tabnet_n_a = tabnet_n_a
        self.tabnet_n_steps = tabnet_n_steps
        self.torch_batch_size = torch_batch_size

    def _build_model(self, stack, n_features):
        """Arquitectura real del método; la implementan las subclases."""
        raise NotImplementedError

    def _forward(self, model, x, observed):
        """Devuelve (reconstrucción, datos auxiliares para la pérdida)."""
        return model(x), {}

    def _loss(self, recon, aux, target, mask):
        """MSE sobre celdas observadas; las subclases pueden añadir términos."""
        return ((recon - target) ** 2 * mask).sum() / mask.sum().clamp(min=1)

    def fit(self, X, y=None):
        """Entrena por mini-lotes; la pérdida de época se pondera por celdas
        observadas (suma de pérdidas de lote × celdas observadas / total de
        celdas observadas de la época), que es la media global del criterio y
        se usa igual para early stopping y para la mejor pérdida.

        Cada época permuta las filas (RNG numpy con ``self.seed``) y reparte
        el total en lotes casi iguales de hasta ``torch_batch_size`` filas para
        evitar un lote final de tamaño 1 (BatchNorm de TabNet no admite lotes
        de 1 fila); el denoising del 10 % se aplica dentro de cada lote.
        """
        X = np.asarray(X, dtype=np.float64)
        observed_np = ~np.isnan(X)
        self.fill_values_ = column_fill_values(X)
        self.stack_ = import_torch_stack()
        self.model_ = None
        self.device_ = resolve_torch_device(self.device, self.stack_)
        if self.device_ is None:
            print(f'[DEGRADACIÓN] {self.family}: sin torch en este entorno, '
                  'NO se ejecuta el método (relleno media/moda por columna). '
                  'Instalar requeriments.txt y verificar GPU en destino (Task 10).')
            return self
        torch = self.stack_['torch']
        torch.manual_seed(self.seed)
        model = self._build_model(self.stack_, X.shape[1]).to(self.device_)
        optimizer_cls = getattr(torch.optim, OLA_CONFIG['ae_optimizer'])
        optimizer = optimizer_cls(model.parameters(), lr=self.lr,
                                  weight_decay=self.weight_decay)
        X0 = np.where(observed_np, X, self.fill_values_).astype('float32')
        rng = np.random.default_rng(self.seed)
        best_loss, patience = np.inf, 0
        model.train()
        for _ in range(self.epochs):
            epoch_loss, epoch_observed = 0.0, 0.0
            for batch_idx in torch_training_batches(
                    X0.shape[0], self.torch_batch_size, rng):
                observed_batch = observed_np[batch_idx]
                x_batch = torch.tensor(X0[batch_idx], device=self.device_)
                mask_batch = torch.tensor(
                    observed_batch.astype('float32'), device=self.device_)
                # Denoising: se ocultan celdas observadas y se reconstruyen
                # las originales, sólo dentro del lote actual.
                corrupted = torch.where(
                    (torch.rand_like(x_batch) < 0.1) & mask_batch.bool(),
                    torch.zeros_like(x_batch), x_batch)
                recon, aux = self._forward(model, corrupted, observed_batch)
                loss = self._loss(recon, aux, x_batch, mask_batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                observed_count = float(observed_batch.sum())
                epoch_loss += float(loss.detach().cpu()) * observed_count
                epoch_observed += observed_count
            value = epoch_loss / max(epoch_observed, 1.0)
            if value < best_loss - 1e-8:
                best_loss, patience = value, 0
            else:
                patience += 1
                if patience >= self.early_stopping:
                    break
        model.eval()
        self.model_ = model
        return self

    def transform(self, X):
        """Imputa por mini-lotes, con ``torch.no_grad()`` y sin límite mínimo
        de lote (un lote de 1 fila es válido en inferencia)."""
        X = np.asarray(X, dtype=np.float64)
        missing = np.isnan(X)
        out = np.where(missing, self.fill_values_, X)
        if self.model_ is not None:
            torch = self.stack_['torch']
            with torch.no_grad():
                pred = np.empty_like(out)
                for start, stop in torch_row_batches(
                        out.shape[0], self.torch_batch_size):
                    observed_batch = ~missing[start:stop]
                    recon, _ = self._forward(
                        self.model_,
                        torch.tensor(out[start:stop].astype('float32'),
                                     device=self.device_),
                        observed_batch)
                    pred[start:stop] = recon.cpu().numpy()
            out = np.where(missing, pred, out)
        return out


class AutoencoderImputer(TorchModelImputer):
    """DAE (variante 'dae') y VAE ('vae') del catálogo OLA en `autoencoder`.

    Encoder de 2 capas → cuello de botella pₜ = p/θ² → decoder de 2 capas;
    VAE añade mu/logvar, reparametrización y término KL en la pérdida.
    """
    family = 'autoencoder'
    vae_beta = 1.0

    def _build_model(self, stack, n_features):
        torch = stack['torch']
        base = _lightning_base(stack)
        latent = ae_latent_dim(n_features, self.theta)
        hidden = max(latent, int(n_features / self.theta))

        if self.variant == 'vae':
            class _VAE(base):
                def __init__(self):
                    super().__init__()
                    self.encoder = torch.nn.Sequential(
                        torch.nn.Linear(n_features, hidden), torch.nn.ReLU(),
                        torch.nn.Linear(hidden, 2 * latent))
                    self.decoder = torch.nn.Sequential(
                        torch.nn.Linear(latent, hidden), torch.nn.ReLU(),
                        torch.nn.Linear(hidden, n_features))

                def forward(self, x):
                    mu, logvar = self.encoder(x).chunk(2, dim=-1)
                    z = mu
                    if self.training:
                        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
                    return self.decoder(z), mu, logvar
            return _VAE()

        class _DAE(base):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Sequential(
                    torch.nn.Linear(n_features, hidden), torch.nn.ReLU(),
                    torch.nn.Linear(hidden, latent), torch.nn.ReLU())
                self.decoder = torch.nn.Sequential(
                    torch.nn.Linear(latent, hidden), torch.nn.ReLU(),
                    torch.nn.Linear(hidden, n_features))

            def forward(self, x):
                return self.decoder(self.encoder(x))
        return _DAE()

    def _forward(self, model, x, observed):
        out = model(x)
        if self.variant == 'vae':
            recon, mu, logvar = out
            return recon, {'mu': mu, 'logvar': logvar}
        return out, {}

    def _loss(self, recon, aux, target, mask):
        loss = super()._loss(recon, aux, target, mask)
        if self.variant == 'vae':
            mu, logvar = aux['mu'], aux['logvar']
            kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
            loss = loss + self.vae_beta * kl
        return loss


class TransformerImputer(TorchModelImputer):
    """Transformer del OLA: un token POR VARIABLE, atención multi-cabeza
    (nhead > 1) y máscara de atención que excluye claves de variables ausentes."""
    family = 'transformer'

    def _build_model(self, stack, n_features):
        torch = stack['torch']
        base = _lightning_base(stack)
        latent = ae_latent_dim(n_features, self.theta)
        n_tokens = transformer_token_count(n_features)
        d_model = transformer_d_model(n_features, self.nhead)
        nhead = transformer_nhead(d_model, self.nhead)
        layers = self.layers  # closure: dentro de la clase anidada self es el nn.Module

        class _FeatureTransformer(base):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Linear(1, d_model)
                layer = torch.nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=nhead,
                    dim_feedforward=max(latent, d_model), batch_first=True)
                self.encoder = torch.nn.TransformerEncoder(
                    layer, num_layers=max(1, layers))
                self.head = torch.nn.Linear(d_model, 1)

            def forward(self, x, attn_mask=None):
                # (B, p) -> (B, p, d_model): p tokens = p variables
                tokens = self.embed(x.reshape(-1, n_tokens, 1))
                encoded = self.encoder(tokens, mask=attn_mask)
                return self.head(encoded).squeeze(-1)
        return _FeatureTransformer()

    def _forward(self, model, x, observed):
        torch = self.stack_['torch']
        nhead = transformer_nhead(transformer_d_model(observed.shape[1], self.nhead),
                                  self.nhead)
        # observed es el lote actual (fit/transform trocean filas): la máscara
        # (B_lote·nhead, p, p) queda acotada por torch_batch_size.
        attn = torch.from_numpy(transformer_attention_mask(observed, nhead))
        return model(x, attn_mask=attn.to(self.device_)), {}


class TabNetImputer(TorchModelImputer):
    """TabNet real vía ``pytorch_tabnet.TabNetNoEmbeddings`` (decisión por pasos,
    atención sparsemax y n_steps) cuando la dependencia está instalada.

    Si falta pytorch-tabnet pero hay torch, el MLP con compuerta es una
    DEGRADACIÓN explícita (aviso), NO una implementación de TabNet.
    """
    family = 'tabnet'
    lambda_sparse = 1e-3  # regularización de sparsidad del TabNet real

    def _build_model(self, stack, n_features):
        torch = stack['torch']
        base = _lightning_base(stack)
        if stack['tabnet'] is not None:
            self.tabnet_active_ = True
            net = stack['tabnet'](
                input_dim=n_features, output_dim=n_features,
                n_d=self.tabnet_n_d, n_a=self.tabnet_n_a,
                n_steps=self.tabnet_n_steps, gamma=1.3,
                n_independent=2, n_shared=2,
                virtual_batch_size=128, momentum=0.02, mask_type='sparsemax')

            class _TabNet(base):
                def __init__(self):
                    super().__init__()
                    self.net = net

                def forward(self, x):
                    # pytorch-tabnet 4.1.0 guarda ``group_attention_matrix``
                    # como tensor PLANO (no register_buffer): model.to(device)
                    # NO lo mueve y matmul(M, matriz) falla con «cuda:0 and
                    # cpu». Sincronizarla con el device de x ANTES del forward.
                    # Guardas de .device/.to: sin torch a nivel de módulo y sin
                    # romper stacks simulados/MagicMock sin ese atributo.
                    encoder = getattr(self.net, 'encoder', None)
                    matrix = getattr(encoder, 'group_attention_matrix', None)
                    device = getattr(x, 'device', None)
                    matrix_device = getattr(matrix, 'device', None)
                    if (device is not None
                            and isinstance(getattr(matrix_device, 'type', None), str)
                            and matrix_device != device
                            and callable(getattr(matrix, 'to', None))):
                        encoder.group_attention_matrix = matrix.to(device)
                    return self.net(x)  # (reconstrucción, pérdida de sparsidad)
            return _TabNet()

        self.tabnet_active_ = False
        print('[DEGRADACIÓN] tabnet: pytorch-tabnet no instalado; MLP con '
              'compuerta, NO es TabNet. Instalar requeriments.txt en destino.')
        latent = ae_latent_dim(n_features, self.theta)

        class _Gated(base):
            def __init__(self):
                super().__init__()
                self.features = torch.nn.Linear(n_features, latent)
                self.gate = torch.nn.Linear(n_features, latent)
                self.out = torch.nn.Linear(latent, n_features)

            def forward(self, x):
                return self.out(torch.relu(self.features(x))
                                * torch.sigmoid(self.gate(x)))
        return _Gated()

    def _forward(self, model, x, observed):
        if getattr(self, 'tabnet_active_', False):
            recon, m_loss = model(x)
            return recon, {'m_loss': m_loss}
        return model(x), {}

    def _loss(self, recon, aux, target, mask):
        loss = super()._loss(recon, aux, target, mask)
        if 'm_loss' in aux:
            loss = loss + self.lambda_sparse * aux['m_loss']
        return loss


# Las 3 claves deep del catálogo apuntan a sus arquitecturas reales.
DEEP_IMPUTERS = {
    'autoencoder': AutoencoderImputer,
    'transformer': TransformerImputer,
    'tabnet': TabNetImputer,
}


def _deep_imputer(imputer_cls, cfg, random_state):
    """Aplica la configuración OLA del autoencoder a los 3 modelos Torch."""
    return imputer_cls(
        layers=cfg.get('layers', OLA_CONFIG['ae_layers']),
        theta=cfg.get('theta', OLA_CONFIG['ae_theta']),
        variant=cfg.get('variant', OLA_CONFIG['ae_variant']),
        epochs=cfg.get('epochs', OLA_CONFIG['ae_epochs']),
        lr=cfg.get('lr', OLA_CONFIG['ae_lr']),
        weight_decay=cfg.get('weight_decay', OLA_CONFIG['ae_weight_decay']),
        early_stopping=cfg.get('early_stopping', OLA_CONFIG['ae_early_stopping']),
        nhead=cfg.get('nhead', OLA_CONFIG['transformer_nhead']),
        tabnet_n_d=cfg.get('tabnet_n_d', OLA_CONFIG['tabnet_n_d']),
        tabnet_n_a=cfg.get('tabnet_n_a', OLA_CONFIG['tabnet_n_a']),
        tabnet_n_steps=cfg.get('tabnet_n_steps', OLA_CONFIG['tabnet_n_steps']),
        torch_batch_size=cfg.get('torch_batch_size',
                                 OLA_CONFIG['torch_batch_size']),
        seed=cfg.get('seed', random_state),
        device=cfg.get('device', OLA_CONFIG['device']),
    )


def _boosting_estimator(cfg, random_state):
    """xgboost/lightgbm con importación diferida; fallback a sklearn aquí."""
    n_estimators = cfg.get('n_estimators', 100)
    learning_rate = cfg.get('learning_rate', 0.1)
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=n_estimators, learning_rate=learning_rate,
                            random_state=random_state, n_jobs=2, verbosity=0)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=n_estimators, learning_rate=learning_rate,
                             random_state=random_state, n_jobs=2, verbose=-1)
    except ImportError:
        pass
    return GradientBoostingRegressor(n_estimators=n_estimators,
                                     learning_rate=learning_rate,
                                     random_state=random_state)

# Clase principal para el experimento de imputación

class ImputationExperiment:
    """
    Clase principal para ejecutar experimentos de imputación con validación cruzada.
    """
    
    def __init__(self, n_folds=5, random_state=42):
        self.n_folds = n_folds
        self.random_state = random_state
        self.results = {}
        self.imputation_methods = {}
        self.studies = {}               # {method_name: [study_rep1, study_rep2, ...]} (Optuna)
        self.repeated_results = None    # Resultados del esquema hold-out repetido
        self.setup_imputers()
        
    def setup_imputers(self):
        """Configura el catálogo de 15 métodos con la OLA_CONFIG por defecto."""
        print("ImputationExperiment -Setting up Imputers")
        self.imputation_methods = {
            name: self._build_imputer_with_params(name, {})
            for name in METHOD_REGISTRY
        }
        print(f"ImputationExperiment:setup_imputers - Configurados {len(self.imputation_methods)} métodos de imputación")
        print(f"ImputationExperiment:setup_imputers - Listado de metodos de imputación:{list(self.imputation_methods.keys())}")
        
    def create_dataset_with_missingness(self, X, y=None, missing_rate=0.2,
                                        mechanism="MCAR", seed=None,
                                        feature_types=None):
        """Crea un dataset con valores faltantes delegando en ``missingness.ampute``."""
        print("ImputationExperiment:create_dataset_with_missingness - Starting process create_dataset_with_missingness")
        return missingness.ampute(
            X, mechanism, missing_rate,
            self.random_state if seed is None else seed, feature_types
        )
    
    def evaluate_imputation_method(self, X, y, method_name, imputer, cv_splitter):
        """
        Evalúa un método de imputación usando validación cruzada.
        El objetivo es medir qué tan bien se reconstruyen los valores faltantes.
        """
        print(f"ImputationExperiment - Evaluating imputation method: {method_name} ")
        
        scores = {
            'mse': [],
            'mae': [],
            'r2': [],
            'imputation_time': []
        }
        
        fold_results = []

        for fold_idx, (train_idx, val_idx) in enumerate(cv_splitter.split(X, y)):
            # X_..._fold contiene los datos CON valores faltantes
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            # y_..._fold contiene los datos originales COMPLETOS (ground truth)
            y_val_fold = y[val_idx]

            # Task 8: TODOS los métodos (incluidos los del catálogo
            # TRANSDUCTIVE_METHODS) se ajustan en el pliegue de entrenamiento y
            # se aplican en el de validación. Ningún fit_transform sobre la
            # validación: era la fuga denunciada en C25/C30/C31.
            pipeline = Pipeline([
                ('scaler', SafeMinMaxScaler()),
                ('imputer', imputer)
            ])
            start_time = time.perf_counter()
            pipeline.fit(X_train_fold)
            X_val_imputed = pipeline.transform(X_val_fold)
            imputation_time = time.perf_counter() - start_time

            # Escalar y_val_fold para comparación justa
            scaler = pipeline.named_steps['scaler']
            y_val_fold_scaled = scaler.transform(y_val_fold)

            # 3. Identificar qué valores fueron imputados en el set de validación
            missing_mask_val = np.isnan(X_val_fold)
            
            # Si no hay valores faltantes en este fold de validación, no podemos medir el error.
            if not np.any(missing_mask_val):
                continue

            # 4. Extraer los valores originales y los imputados solo donde había NaN
            original_values = y_val_fold_scaled[missing_mask_val]
            imputed_values = X_val_imputed[missing_mask_val]

            # 5. Calcular métricas sobre los valores reconstruidos
            mse = mean_squared_error(original_values, imputed_values)
            mae = mean_absolute_error(original_values, imputed_values)
            r2 = r2_score(original_values, imputed_values)
            
            scores['mse'].append(mse)
            scores['mae'].append(mae)
            scores['r2'].append(r2)
            scores['imputation_time'].append(imputation_time)
            
            fold_results.append({
                'fold': fold_idx + 1,
                'mse': mse,
                'mae': mae,
                'r2': r2,
                'imputation_time': imputation_time
            })
        
        # Calcular estadísticas agregadas
        results = {
            'method': method_name,
            'mean_mse': np.mean(scores['mse']),
            'std_mse': np.std(scores['mse']),
            'mean_mae': np.mean(scores['mae']),
            'std_mae': np.std(scores['mae']),
            'mean_r2': np.mean(scores['r2']),
            'std_r2': np.std(scores['r2']),
            'mean_time': np.mean(scores['imputation_time']),
            'fold_results': fold_results
        }
        
        return results
    
    def _select_not_missing_values_tuples(self, X):
        """
        Obtener el subconjunto de elementos que no tienen valores faltantes.
        Esto es útil para un análisis de "casos completos".

        Args:
            X (np.ndarray): El conjunto de datos, posiblemente con valores faltantes.

        Returns:
            np.ndarray: Un nuevo array que contiene solo las filas de X 
                        que no tienen ningún valor NaN.
        """
        # np.isnan(X) crea una máscara booleana (True donde hay NaN)
        # .any(axis=1) comprueba si alguna columna en una fila es True (es decir, tiene un NaN)
        # El operador ~ invierte la máscara, seleccionando filas donde NO hay NaN.
        complete_rows_mask = ~np.isnan(X).any(axis=1)
        
        print(f"ImputationExperiment:_select_not_missing_values_tuples - Encontrados {np.sum(complete_rows_mask)} registros completos de un total de {X.shape[0]}.")

        return X[complete_rows_mask]
    
    def _iterative_imputer(self, estimator, cfg):
        """IterativeImputer para los métodos de regresión (sin Optuna de por medio)."""
        return IterativeImputer(
            estimator=estimator,
            max_iter=cfg.get('max_iter', OLA_CONFIG['mice_max_iter']),
            random_state=cfg.get('random_state', self.random_state),
            initial_strategy='mean',
            sample_posterior=cfg.get('sample_posterior', False),
            n_nearest_features=cfg.get('n_nearest_features', None)
        )

    def _build_imputer_with_params(self, method_name, params):
        """
        Construye una instancia de imputador con parámetros específicos.
        Los valores por defecto son los de OLA_CONFIG/DEFAULT_PARAMS, de modo
        que la matriz completa se puede ejecutar sin depender de Optuna.
        
        Args:
            method_name: Nombre del método
            params: Dict con parámetros
        
        Returns:
            Imputador instanciado
        """
        method_name_lower = method_name.lower()
        cfg = dict(DEFAULT_PARAMS.get(method_name_lower, {}))
        cfg.update(params or {})
        rs = cfg.get('random_state', self.random_state)

        if method_name_lower == 'mean_mode':
            return MeanModeImputer()
        elif method_name_lower == 'hotdeck_knn':
            return KNNImputer(
                n_neighbors=cfg.get('k', OLA_CONFIG['k']),
                weights='uniform',
                metric=OLA_CONFIG['knn_metric'],  # Euclidiana
                add_indicator=False
            )
        elif method_name_lower == 'decision_tree':
            return self._iterative_imputer(
                DecisionTreeRegressor(max_depth=cfg.get('max_depth', 6), random_state=rs), cfg)
        elif method_name_lower == 'svm':
            return self._iterative_imputer(SVR(C=cfg.get('C', 1.0)), cfg)
        elif method_name_lower == 'mlp':
            return self._iterative_imputer(MLPRegressor(
                hidden_layer_sizes=cfg.get('hidden_layer_sizes', (64,)),
                max_iter=cfg.get('mlp_max_iter', 200),
                alpha=cfg.get('alpha', 0.01),
                random_state=rs), cfg)
        elif method_name_lower == 'miss_forest':
            return MissForestWrapper(
                n_estimators=cfg.get('n_estimators', 30),
                max_iter=cfg.get('max_iter', OLA_CONFIG['mice_rf_max_iter']),
                random_state=rs,
                n_jobs=cfg.get('n_jobs', 2)
            )
        elif method_name_lower == 'bagging_svm':
            return self._iterative_imputer(BaggingRegressor(
                estimator=SVR(C=cfg.get('C', 1.0)),
                n_estimators=cfg.get('n_estimators', 10),
                random_state=rs), cfg)
        elif method_name_lower == 'bagging_mlp':
            return self._iterative_imputer(BaggingRegressor(
                estimator=SampleWeightFreeMLPRegressor(
                    hidden_layer_sizes=(32,),
                    max_iter=cfg.get('mlp_max_iter', 100),
                    random_state=rs),
                n_estimators=cfg.get('n_estimators', 5),
                random_state=rs), cfg)
        elif method_name_lower == 'boosting':
            return self._iterative_imputer(_boosting_estimator(cfg, rs), cfg)
        elif method_name_lower == 'mice':
            return IterativeImputer(
                estimator=BayesianRidge(),
                max_iter=cfg.get('max_iter', 3),
                random_state=rs,
                sample_posterior=cfg.get('sample_posterior', False),  # reduce RAM
                n_nearest_features=cfg.get('n_nearest_features', None)
            )
        elif method_name_lower == 'soft_impute':
            return SoftImputeCustom(
                max_iters=cfg.get('max_iters', 100),
                threshold=cfg.get('threshold', 1e-3),
                verbose=False
            )
        elif method_name_lower == 'gain':
            return GAIN(
                epochs=cfg.get('epochs', 100),
                batch_size=cfg.get('batch_size', 256),
                hint_rate=cfg.get('hint_rate', 0.9),
                alpha=cfg.get('alpha', 100),
                lr=cfg.get('lr', 1e-3),
                seed=cfg.get('seed', rs)
            )
        elif method_name_lower in DEEP_IMPUTERS:
            return _deep_imputer(DEEP_IMPUTERS[method_name_lower], cfg, rs)
        else:
            # Fallback: devolver el configurado por defecto (métodos heredados).
            if method_name in self.imputation_methods:
                return copy.deepcopy(self.imputation_methods[method_name])
            return SimpleImputer(strategy='mean')
    
    def _evaluate_imputation_on_data(self, imputer, X_missing, y_ground_truth, scaler_fitted=None):
        """
        Evalúa un imputador ya ajustado sobre datos con missing, comparando 
        únicamente en las posiciones NaN contra y_ground_truth (completo).
        
        Args:
            imputer: Imputador ajustado o callable (fit_transform)
            X_missing: np.ndarray con NaN
            y_ground_truth: np.ndarray completo (ground truth)
            scaler_fitted: MinMaxScaler ya ajustado (opcional). Si se pasa, 
                           se usará para escalar y_ground_truth antes de comparar.
        
        Returns:
            dict con mse, mae, r2
        """
        if scaler_fitted is not None:
            X_m_scaled = scaler_fitted.transform(X_missing)
            y_gt_scaled = scaler_fitted.transform(y_ground_truth)
        else:
            X_m_scaled = X_missing.copy()
            y_gt_scaled = y_ground_truth.copy()

        # Task 8: aplicar el imputador YA ajustado; ningún fit_transform sobre
        # los datos evaluados (cerraba la fuga de los transductivos).
        X_imp_scaled = imputer.transform(X_m_scaled)

        # Métricas solo en posiciones NaN
        missing_mask = np.isnan(X_missing)
        if not np.any(missing_mask):
            return {'mse': np.nan, 'mae': np.nan, 'r2': np.nan}
        
        original_values = y_gt_scaled[missing_mask]
        imputed_values = X_imp_scaled[missing_mask]
        
        mse = mean_squared_error(original_values, imputed_values)
        mae = mean_absolute_error(original_values, imputed_values)
        try:
            r2 = r2_score(original_values, imputed_values)
        except Exception:
            r2 = np.nan
        
        return {'mse': mse, 'mae': mae, 'r2': r2}
    
    ## ------------------------------------
    ## 2. Métodos de Evaluación y Ejecución
    ## ------------------------------------
    def run_experiment(self, X, y = None, missing_rate=0.2, complete_sample_frac=0.3,
                       mechanism="MCAR", feature_types=None):
        """
        Ejecuta el experimento completo de comparación de métodos de imputación.
        
        Args:
            X (np.ndarray): Datos originales (pueden contener NaN).
            y (np.ndarray, optional): Etiquetas o ground truth. Si None, se usa copia de X.
            missing_rate (float): Proporción de valores a enmascarar artificialmente [0, 1].
            complete_sample_frac (float): Fracción de registros completos a usar para el experimento (e.g. 0.3 = 30%).
            mechanism (str): MCAR, MAR, MNAR o SME (esquemas del OLA §2.3 + PYME).
            feature_types (missingness.FeatureTypes): nombres/tipos de las columnas.
        """
        self.feature_types = feature_types
        print(f"ImputationExperiment:run_experiment - Running experiment ")
        print("ImputationExperiment:run_experiment - Iniciando experimento de imputación con validación cruzada")
        # print("=" * 60)
        
        # 1. Filtrar solo los registros completamente observados
        X_complete = self._select_not_missing_values_tuples(X)
        print(f"ImputationExperiment:run_experiment - Datos completos encontrados: {X_complete.shape}")

        if X_complete.shape[0] == 0:
            raise ValueError("No se encontraron registros completamente observados en el dataset.")

        # 2. Muestrear aleatoriamente un subconjunto de los registros completos
        n_total_complete = X_complete.shape[0]
        n_sample = int(np.floor(complete_sample_frac * n_total_complete))
        n_sample = max(1, n_sample)  # Asegurar al menos 1 muestra

        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(n_total_complete, size=n_sample, replace=False)
        X_sampled = X_complete[indices]

        print(f"ImputationExperiment:run_experiment - Submuestra seleccionada: {X_sampled.shape} "
            f"({complete_sample_frac*100:.1f}% de los datos completos)")

        # 3. Si y es None, usar copia del subconjunto como ground truth
        if y is None:
            y_sampled = X_sampled.copy()
        else:
            # Si y fue proporcionado, debe tener las mismas filas que X.
            # Pero como estamos muestreando solo filas completas de X, asumimos que y ya está alineado.
            # Para mayor seguridad, también muestreamos y con los mismos índices originales:
            # (Opcional: solo si y es un array del mismo tamaño que X original)
            if hasattr(y, 'shape') and y.shape[0] == X.shape[0]:
                # Necesitaríamos conocer qué filas completas tomamos en X para alinear y.
                # Esto es más complejo. Dado tu uso actual (y = X), lo simplificamos:
                y_sampled = X_sampled.copy()
            else:
                y_sampled = X_sampled.copy()
        
        # 4. Introducir artificialmente valores faltantes en la submuestra
        X_missing, missing_mask = self.create_dataset_with_missingness(
            X_sampled, y_sampled, missing_rate,
            mechanism=mechanism, feature_types=feature_types
        )
        
        print(f"ImputationExperiment:run_experiment - Dataset creado con {missing_rate*100:.1f}% de valores faltantes")
        print(f"ImputationExperiment:run_experiment - Dimensiones finales: {X_missing.shape}")
        print(f"ImputationExperiment:run_experiment - Total de valores faltantes: {np.sum(np.isnan(X_missing))}")

        
        # 5. Configurar validación cruzada
        cv_splitter = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)

        # 6. Evaluar cada método
        self.results = {}
        for method_name, imputer in self.imputation_methods.items():
            print(f"\nImputationExperiment:run_experiment - Evaluando método: {method_name}")
            print("-" * 40)
            
            try:
                result = self.evaluate_imputation_method(
                    X_missing, y_sampled, method_name, imputer, cv_splitter
                )
                self.results[method_name] = result
                
                print(f"✓ MSE promedio: {result['mean_mse']:.4f} (±{result['std_mse']:.4f})")
                print(f"✓ MAE promedio: {result['mean_mae']:.4f} (±{result['std_mae']:.4f})")
                print(f"✓ R² promedio: {result['mean_r2']:.4f} (±{result['std_r2']:.4f})")
                print(f" Tiempo promedio: {result['mean_time']:.4f}")
                
            except Exception as e:
                print(f"✗ Error evaluando {method_name}: {str(e)}")
                continue
        
        print(f"\nImputationExperiment:run_experiment - Experimento completado. Evaluados {len(self.results)} métodos.")

    def create_results_dataframe(self):
        """Crea un DataFrame con los resultados agregados."""
        
        print(f"ImputationExperiment:create_results_dataframe - Creating results dataframe")
        
        if not self.results:
            raise ValueError("No hay resultados para mostrar. Ejecuta run_experiment primero.")
        
        results_list = []
        for method_name, result in self.results.items():
            results_list.append({
                'Método': method_name,
                'MSE Media': result['mean_mse'],
                'MSE Std': result['std_mse'],
                'MAE Media': result['mean_mae'],
                'MAE Std': result['std_mae'],
                'R² Media': result['mean_r2'],
                'R² Std': result['std_r2'],
                'Tiempo Medio (s)': result['mean_time']
            })
        
        return pd.DataFrame(results_list).sort_values('MSE Media')
    
    ##----------------------------
    ## 3. Métodos de Visualización
    ##----------------------------
    
    def plot_results_comparison(self, save_path=None):
        """
        Crea visualizaciones comparativas de los resultados.
        """
        print(f"ImputationExperiment - Plotting results comparison")
        
        if not self.results:
            raise ValueError("No hay resultados para visualizar.")
        
        # Crear figura con subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Comparación de Métodos de Imputación con Validación Cruzada', 
                        fontsize=16, fontweight='bold', color=COLORS['primary'])
        
        # Preparar datos para visualización
        methods = list(self.results.keys())
        mse_means = [self.results[m]['mean_mse'] for m in methods]
        mse_stds = [self.results[m]['std_mse'] for m in methods]
        mae_means = [self.results[m]['mean_mae'] for m in methods]
        mae_stds = [self.results[m]['std_mae'] for m in methods]
        r2_means = [self.results[m]['mean_r2'] for m in methods]
        r2_stds = [self.results[m]['std_r2'] for m in methods]
        
        # 1. Gráfico de MSE
        axes[0,0].bar(methods, mse_means, yerr=mse_stds, 
                        color=COLORS['primary'], alpha=0.7, capsize=5)
        axes[0,0].set_title('Error Cuadrático Medio (MSE)', fontweight='bold')
        axes[0,0].set_ylabel('MSE')
        axes[0,0].tick_params(axis='x', rotation=45)
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. Gráfico de MAE
        axes[0,1].bar(methods, mae_means, yerr=mae_stds, 
                        color=COLORS['accent'], alpha=0.7, capsize=5)
        axes[0,1].set_title('Error Absoluto Medio (MAE)', fontweight='bold')
        axes[0,1].set_ylabel('MAE')
        axes[0,1].tick_params(axis='x', rotation=45)
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. Gráfico de R²
        axes[1,0].bar(methods, r2_means, yerr=r2_stds, 
                        color=COLORS['light_green'], alpha=0.7, capsize=5)
        axes[1,0].set_title('Coeficiente de Determinación (R²)', fontweight='bold')
        axes[1,0].set_ylabel('R²')
        axes[1,0].tick_params(axis='x', rotation=45)
        axes[1,0].grid(True, alpha=0.3)
        
        # 4. Gráfico de tiempos de ejecución
        times = [self.results[m]['mean_time'] for m in methods]
        axes[1,1].bar(methods, times, color=COLORS['warm_brown'], alpha=0.7)
        axes[1,1].set_title('Tiempo de Ejecución Promedio', fontweight='bold')
        axes[1,1].set_ylabel('Tiempo (segundos)')
        axes[1,1].tick_params(axis='x', rotation=45)
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                        facecolor='white', edgecolor='none')
            print(f"Figura guardada en: {save_path}")
        
        plt.show()

    def plot_fold_details(self, method_name, save_path=None):
        """
        Visualiza los resultados detallados por fold para un método específico.
        """
        
        print(f"ImputationExperiment - Plot fold details")
        
        if method_name not in self.results:
            raise ValueError(f"Método '{method_name}' no encontrado en los resultados.")
        
        fold_results = self.results[method_name]['fold_results']
        folds = [r['fold'] for r in fold_results]
        mse_scores = [r['mse'] for r in fold_results]
        mae_scores = [r['mae'] for r in fold_results]
        r2_scores = [r['r2'] for r in fold_results]
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f'Detalles por Fold - Método: {method_name}', 
                        fontsize=16, fontweight='bold', color=COLORS['primary'])
        
        # MSE por fold
        axes[0].plot(folds, mse_scores, 'o-', color=COLORS['primary'], linewidth=2, markersize=8)
        axes[0].set_title('MSE por Fold', fontweight='bold')
        axes[0].set_xlabel('Fold')
        axes[0].set_ylabel('MSE')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xticks(folds)
        
        # MAE por fold
        axes[1].plot(folds, mae_scores, 's-', color=COLORS['accent'], linewidth=2, markersize=8)
        axes[1].set_title('MAE por Fold', fontweight='bold')
        axes[1].set_xlabel('Fold')
        axes[1].set_ylabel('MAE')
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xticks(folds)
        
        # R² por fold
        axes[2].plot(folds, r2_scores, '^-', color=COLORS['light_green'], linewidth=2, markersize=8)
        axes[2].set_title('R² por Fold', fontweight='bold')
        axes[2].set_xlabel('Fold')
        axes[2].set_ylabel('R²')
        axes[2].grid(True, alpha=0.3)
        axes[2].set_xticks(folds)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                        facecolor='white', edgecolor='none')
            print(f"Figura detallada guardada en: {save_path}")
        
        plt.show()

    def generate_ranking_report(self):
        """Genera un reporte de ranking de métodos de imputación."""
        
        print(f"ImputationExperiment - Generating ranking report")
        
        if not self.results:
            raise ValueError("No hay resultados para generar reporte.")
        
        df = self.create_results_dataframe()
        
        print("\n" + "="*80)
        print("RANKING DE MÉTODOS DE IMPUTACIÓN")
        print("="*80)
        print("\nRanking basado en MSE (menor es mejor):")
        print("-" * 50)
        
        for i, (_, row) in enumerate(df.iterrows(), 1):
            print(f"{i:2d}. {row['Método']:<20} | MSE: {row['MSE Media']:.4f} ± {row['MSE Std']:.4f}")
        
        print("\nRanking basado en R² (mayor es mejor):")
        print("-" * 50)
        
        df_r2 = df.sort_values('R² Media', ascending=False)
        for i, (_, row) in enumerate(df_r2.iterrows(), 1):
            print(f"{i:2d}. {row['Método']:<20} | R²: {row['R² Media']:.4f} ± {row['R² Std']:.4f}")
        
        return df

    def tune_with_optuna(self, method_name, X_train_missing, y_train_ground_truth, 
                        inner_cv_splits=5, n_trials=30, metric='mse', random_state=None):
        """
        Realiza búsqueda de hiperparámetros con Optuna usando solo el conjunto de entrenamiento (70%).
        Usa 5-CV interno: SOLO los folds de entrenamiento se usan para búsqueda;
        el pliegue interno restante es de VALIDACIÓN, nunca de prueba (C28).
        ``X_train_missing`` llega escalado antes de amputar (Task 8): la búsqueda
        no reescala ni reajusta nada sobre el 30% reservado (C25, C30, C31).
        
        Args:
            method_name: Nombre del método a tunear
            X_train_missing: Datos de train con NaN artificiales
            y_train_ground_truth: Ground truth completo del train
            inner_cv_splits: Número de folds internos (5 por defecto)
            n_trials: Número de trials de Optuna
            metric: 'mse' (minimizar), 'mae' (minimizar), 'r2' (maximizar)
            random_state: Semilla para reproducibilidad
        
        Returns:
            tuple (best_params, best_score)
        """
        if not OPTUNA_AVAILABLE:
            print("Optuna no está disponible. Usando parámetros por defecto.")
            # Configuración OLA por método (DEFAULT_PARAMS), sin depender de Optuna.
            defaults = dict(DEFAULT_PARAMS.get(method_name.lower(), {}))
            return defaults, np.inf if metric != 'r2' else -np.inf
        
        rs = random_state if random_state is not None else self.random_state
        inner_cv = KFold(n_splits=inner_cv_splits, shuffle=True, random_state=rs)
        
        def objective(trial):
            params = {}
            method_name_lower = method_name.lower()
            # Espacio de búsqueda por método (SEARCH_SPACES): una rama por clave
            # del catálogo, sin cadenas if/elif duplicadas.
            for pname, kind, args, kwargs in SEARCH_SPACES.get(method_name_lower, ()):
                params[pname] = getattr(trial, f'suggest_{kind}')(pname, *args, **kwargs)
            params['random_state'] = rs
            params['seed'] = rs

            # Evaluar con CV interno. Task 8: los datos llegan escalados ANTES
            # de amputar, así que aquí no se ajusta ningún scaler (doble
            # escalado) y tampoco se llama a fit_transform sobre la validación.
            fold_scores = []

            for tr_idx, val_idx in inner_cv.split(X_train_missing, y_train_ground_truth):
                X_tr_f = X_train_missing[tr_idx]
                X_val_f = X_train_missing[val_idx]
                y_val_f = y_train_ground_truth[val_idx]

                imputer_trial = self._build_imputer_with_params(method_name, params)
                imputer_trial.fit(X_tr_f)
                X_val_imp_s = imputer_trial.transform(X_val_f)

                # Métricas del objetivo: sólo celdas amputadas de la validación.
                msk = np.isnan(X_val_f)
                if not np.any(msk):
                    continue
                orig = y_val_f[msk]
                impv = X_val_imp_s[msk]
                finite = np.isfinite(orig) & np.isfinite(impv)
                if not np.any(finite):
                    continue
                orig, impv = orig[finite], impv[finite]
                if metric == 'mse':
                    fold_scores.append(mean_squared_error(orig, impv))
                elif metric == 'mae':
                    fold_scores.append(mean_absolute_error(orig, impv))
                elif metric == 'r2':
                    try:
                        fold_scores.append(r2_score(orig, impv))
                    except Exception:
                        pass

            fold_scores = [s for s in fold_scores if np.isfinite(s)]
            if len(fold_scores) == 0:
                return np.inf if metric != 'r2' else -np.inf
            score_mean = float(np.mean(fold_scores))
            return score_mean if metric != 'r2' else -score_mean  # Optuna maximiza, invertimos si minimizar
        
        direction = 'maximize' if metric == 'r2' else 'minimize'
        study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=rs))
        study.optimize(objective, n_trials=n_trials)
        
        # Guardar study para gráficos de diagnóstico (historial, importancias, etc.)
        if method_name not in self.studies:
            self.studies[method_name] = []
        self.studies[method_name].append(study)
        
        best_params = study.best_params
        best_score = study.best_value
        if metric == 'r2':
            best_score = -best_score
        
        print(f"Optuna completado para {method_name}: best_{metric}={best_score:.4f}, best_params={best_params}")
        return best_params, best_score
    
    def run_experiment_repeated_holdout(self, X, y=None, missing_rate=0.2, test_size=0.3,
                                       n_repeats=5, inner_cv_splits=5, n_trials_optuna=30,
                                       tune_methods=None, metric='mse', random_state=None,
                                       checkpoint=None, resume=True,
                                       mechanism="MCAR", feature_types=None):
        """
        Ejecuta esquema: Hold-out 70/30 repetido + 5-CV interna con Optuna (solo train).
        STEP_NAMES (nomenclatura de la §2.3 del paper) por repetición:
        1. Partición 70/30 (HoldOut externo, cambia cada repetición)
        2. Amputación controlada, tras escalar con las tuplas completas
        3. Ajuste: búsqueda de HP con Optuna y 5-CV interna (validación) en train
        4. Reentrenamiento con TODO train70; después no se ajusta nada
        5. Evaluación: generalización en el 30% reservado, sólo celdas amputadas
        6. Agregación: mediana [IQR] y media±std por métrica, ranking por métrica
        
        Args:
            X: Datos completos o con NaN (se extraen completos)
            y: Opcional, si None usa X.copy()
            missing_rate: % de missing artificial
            test_size: 0.3 para 70/30
            n_repeats: Nº repeticiones (5–30 según coste)
            inner_cv_splits: Nº folds internos (5)
            n_trials_optuna: Nº trials Optuna
            tune_methods: Lista de métodos a tunear. Si None, TUNE_METHODS ('miss_forest', 'mice', 'soft_impute', 'gain')
            metric: Métrica objetivo para Optuna ('mse','mae','r2')
            random_state: Semilla base
            mechanism: MCAR, MAR, MNAR o SME (esquemas del OLA §2.3 + PYME)
            feature_types: nombres/tipos de columna (``missingness.FeatureTypes``)
        
        Returns:
            dict con resultados por repetición y agregados
        """
        print("="*70)
        print("EXPERIMENTO: Hold-out 70/30 repetido + Inner CV + Optuna")
        print("="*70)

        # Task 10: medida real de runtime_s/energy_kwh por (método, repetición)
        # en la máquina destino; import diferido para no cargar scipy/codecarbon
        # en los paths que no ejecutan la matriz.
        import analysis

        rs_base = random_state if random_state is not None else self.random_state
        rng = np.random.default_rng(rs_base)
        # Conservado para Task 8 (MAE por tipo / Error Rate en categóricas).
        self.feature_types = feature_types
        
        # Extraer completos
        X_complete = self._select_not_missing_values_tuples(X)
        if X_complete.shape[0] == 0:
            raise ValueError("No se encontraron registros completamente observados")
        
        if tune_methods is None:
            tune_methods = list(TUNE_METHODS)
        
        # Métodos a evaluar (tuneados) + mantener simples sin tune? evaluar también simples con params por defecto
        methods_to_eval = list(self.imputation_methods.keys())
        
        # Estructura resultados
        results_by_repeat = {m: [] for m in methods_to_eval}
        # Task 10: eficiencia por (método, repetición) para runtime_s/energy_kwh.
        efficiency_by_rep = []

        # Reanudación: con resume=False se descarta el checkpoint anterior
        completed = {}
        if checkpoint is not None:
            if resume:
                completed = checkpoint.load().reps
            else:
                checkpoint.reset()
        
        for rep in range(n_repeats):
            print(f"\n{'='*60}")
            print(f"REPETICIÓN {rep+1}/{n_repeats}")
            print(f"{'='*60}")
            rep_seed = int(rng.integers(0, 10**9))
            if (rep + 1) in completed:
                print(f"Repetición {rep+1} ya completada en checkpoint; se omite")
                if completed[rep + 1].get('rep_seed') != rep_seed:
                    print(f"Aviso: la semilla guardada para la repetición {rep+1} "
                          f"({completed[rep + 1].get('rep_seed')}) no coincide con la esperada ({rep_seed})")
                rec_results = completed[rep + 1].get('results', {})
                prior_failed = completed[rep + 1].get('failed_methods') or []
                if prior_failed:
                    print(f"[AVISO] repetición {rep+1} ya completada con métodos "
                          f"fallidos: {', '.join(prior_failed)}")
                for mname in methods_to_eval:
                    if mname in rec_results:
                        results_by_repeat[mname].append(rec_results[mname])
                # Repetición recuperada del checkpoint: su eficiencia, si existe,
                # ya está en el registro; no se vuelve a medir (idempotencia).
                efficiency_by_rep.append(completed[rep + 1].get('efficiency') or {})
                continue
            rng_rep = np.random.default_rng(rep_seed)
            rep_best_params = {}
            failed_methods = []
            
            # Split 70/30
            n = X_complete.shape[0]
            idx = np.arange(n)
            rng_rep.shuffle(idx)
            n_tr = int((1 - test_size) * n)
            idx_tr, idx_te = idx[:n_tr], idx[n_tr:]
            X_tr_full = X_complete[idx_tr]
            X_te_full = X_complete[idx_te]

            # Escalado ANTES de amputar (C25/C30/C31 y ruling 6→8): el scaler
            # se ajusta sobre las tuplas COMPLETAS del entrenamiento, no sobre
            # los valores observados tras la amputación; así las tasas de
            # ausencia y los mecanismos MAR/MNAR/SME son comparables. No se
            # vuelve a escalar ni en tune_with_optuna ni en el holdout final.
            scaler = SafeMinMaxScaler()
            X_tr_full = scaler.fit_transform(X_tr_full)
            X_te_full = scaler.transform(X_te_full)
            y_tr_full = X_tr_full.copy()
            y_te_full = X_te_full.copy()

            print(f"Split 70/30: train={X_tr_full.shape[0]}, test={X_te_full.shape[0]}")

            # Crear missing artificial: mismo mecanismo y tasa en train/test,
            # generadores default_rng derivados de semillas distintas (sin
            # np.random.seed global).
            X_tr_miss, msk_tr = missingness.ampute(
                X_tr_full, mechanism, missing_rate, rep_seed, feature_types
            )
            X_te_miss, msk_te = missingness.ampute(
                X_te_full, mechanism, missing_rate, rep_seed + 12345, feature_types
            )
            
            print(f"Missing: train={np.sum(np.isnan(X_tr_miss))}, test={np.sum(np.isnan(X_te_miss))}")
            
            # Por cada método
            efficiency = {}
            for mname in methods_to_eval:
                state = {}
                try:
                    print(f"\n--- {mname} (rep {rep+1}) ---")

                    def evaluate_method(mname=mname):
                        """Ajuste + aplicación bajo `analysis.measure_energy` (Task 10)."""
                        if OPTUNA_AVAILABLE and mname in tune_methods:
                            # Buscar mejores HP con solo train70 + inner CV
                            best_params, best_score = self.tune_with_optuna(
                                mname, X_tr_miss, y_tr_full,
                                inner_cv_splits=inner_cv_splits,
                                n_trials=n_trials_optuna,
                                metric=metric,
                                random_state=rep_seed
                            )
                            rep_best_params[mname] = best_params
                            # Reentrenar con TODO train70 usando best_params
                            imputer_final = self._build_imputer_with_params(mname, best_params)
                        else:
                            # Usar params por defecto (OLA_CONFIG)
                            imputer_final = self._build_imputer_with_params(mname, {})

                        # Ajustar en train70 y APLICAR en test30 (solo sobre NaN);
                        # el reentrenamiento es el último ajuste del protocolo.
                        state['res_te'] = self._evaluate_final_holdout(
                            imputer_final, X_tr_miss, X_te_miss, y_te_full,
                            feature_types=feature_types)
                        res_te = state['res_te']
                        print(f"TEST {metric}: {res_te.get(metric, np.nan):.4f} | "
                              f"MSE={res_te['mse']:.4f} MAE={res_te['mae_continuous']:.4f} "
                              f"ErrorRate={res_te['error_rate_categorical']:.4f} R²={res_te['r2']:.4f} | "
                              f"fit={res_te['fit_time']:.3f}s impute={res_te['impute_time']:.3f}s")

                    # Medición real de runtime_s/energy_kwh en la máquina destino;
                    # sin codecarbon/NVML degrada a (runtime_s, NaN) con un aviso.
                    runtime_s, energy_kwh = analysis.measure_energy(evaluate_method)
                    efficiency[mname] = {'runtime_s': runtime_s,
                                         'energy_kwh': energy_kwh}
                    results_by_repeat[mname].append(state['res_te'])
                except Exception as e:
                    # Fallo DE UN MÉTODO: la repetición NO se pierde; se guarda
                    # NaN para este método y la lista failed_methods en checkpoint.
                    print(f"Error en {mname} rep {rep+1}: {e}")
                    failed_methods.append(mname)
                    results_by_repeat[mname].append(empty_result())
                finally:
                    # Liberar referencias locales y caché CUDA del método (si hay
                    # torch+CUDA); sin torch es inocuo. Las excepciones FATALES
                    # fuera de este bucle no se capturan y no checkpointean la rep.
                    state.clear()
                    _release_torch_cuda_cache()
            if failed_methods:
                print(f"[AVISO] repetición {rep+1} con métodos fallidos: "
                      f"{', '.join(failed_methods)}")
            efficiency_by_rep.append(efficiency)

            if checkpoint is not None:
                results_this_rep = {
                    mname: results_by_repeat[mname][-1]
                    for mname in methods_to_eval
                    if results_by_repeat[mname]
                }
                checkpoint.append_rep(rep + 1, rep_seed, results_this_rep,
                                      rep_best_params, efficiency=efficiency,
                                      failed_methods=failed_methods or None)

        # Agregación (Step 6): mediana [IQR] y media±std POR MÉTRICA sobre las
        # repeticiones HoldOut; nunca se promedian medidas de la CV interna.
        self.repeated_results = {
            'by_repeat': results_by_repeat,
            'n_repeats': n_repeats,
            'aggregates': self.aggregate_results(results_by_repeat),
            'efficiency': efficiency_by_rep,
        }
        return self.repeated_results

    def aggregate_results(self, results_by_repeat=None):
        """Mediana [Q1, Q3] y media±std de cada métrica sobre repeticiones.

        Los NaN/None (p. ej. Error Rate sin dummies amputadas en SME_20) se
        omiten; si no queda ningún valor, el agregado es NaN, nunca 0.
        """
        by_repeat = (results_by_repeat if results_by_repeat is not None
                     else self.repeated_results['by_repeat'])
        aggregates = {}
        for mname, vals in by_repeat.items():
            agg = {}
            for metric in RESULT_METRICS:
                finite = _finite_values([v.get(metric) for v in vals])
                agg[f'median_{metric}'] = float(np.median(finite)) if finite else np.nan
                agg[f'q1_{metric}'] = float(np.percentile(finite, 25)) if finite else np.nan
                agg[f'q3_{metric}'] = float(np.percentile(finite, 75)) if finite else np.nan
                agg[f'mean_{metric}'] = float(np.mean(finite)) if finite else np.nan
                agg[f'std_{metric}'] = float(np.std(finite)) if finite else np.nan
            aggregates[mname] = agg
        return aggregates

    def rank_per_metric(self, aggregates=None, metrics=RESULT_METRICS):
        """Ordenación independiente por métrica (C35): ningún ranking único.

        Devuelve ``{metrica: [métodos de mejor a peor]}`` usando la mediana de
        las repeticiones; ``r2`` se ordena de mayor a menor y el resto al revés.
        Los métodos sin mediana finita quedan fuera de esa métrica.
        """
        agg = (aggregates if aggregates is not None
               else self.repeated_results['aggregates'])
        return {
            metric: sorted(
                (m for m, a in agg.items()
                 if _finite_values([a.get(f'median_{metric}')])),
                key=lambda m: agg[m][f'median_{metric}'],
                reverse=metric in HIGHER_IS_BETTER,
            )
            for metric in metrics
        }
    
    def _evaluate_final_holdout(self, imputer_final, X_tr_miss, X_te_miss, y_te_full,
                                feature_types=None):
        """Steps 4–5: último ajuste en train70 y APLICACIÓN en test30.

        Los datos llegan escalados antes de amputar (Task 8): aquí no se ajusta
        ningún scaler ni se reentrena sobre el test, sea o no transductivo.
        Métricas sólo en las celdas de la máscara del 30% reservado; MAE en
        continuas y Error Rate en dummies según ``feature_types``. Un Error Rate
        sin dummies amputadas (SME_20) queda NaN, nunca 0.
        """
        X_tr = np.asarray(X_tr_miss, dtype=float)
        X_te = np.asarray(X_te_miss, dtype=float)
        y_te = np.asarray(y_te_full, dtype=float)

        start = time.perf_counter()
        imputer_final.fit(X_tr)
        fit_time = time.perf_counter() - start
        start = time.perf_counter()
        X_te_imp = np.asarray(imputer_final.transform(X_te), dtype=float)
        impute_time = time.perf_counter() - start

        mask = np.isnan(X_te)
        result = empty_result(fit_time, impute_time)
        cells = mask & np.isfinite(y_te) & np.isfinite(X_te_imp)
        if not np.any(cells):
            return result
        orig, impv = y_te[cells], X_te_imp[cells]
        result['mse'] = float(mean_squared_error(orig, impv))
        result['mae'] = float(mean_absolute_error(orig, impv))
        try:
            result['r2'] = float(r2_score(orig, impv))
        except Exception:
            result['r2'] = np.nan

        types = missingness._coerce_types(
            y_te, feature_types if feature_types is not None
            else getattr(self, 'feature_types', None))
        columns = np.zeros(X_te.shape[1], dtype=bool)
        columns[list(types.numeric_indices)] = True
        continuous = cells & columns[None, :]
        if np.any(continuous):
            result['mae_continuous'] = float(
                np.mean(np.abs(y_te[continuous] - X_te_imp[continuous])))
        dummies = cells & ~columns[None, :]
        if np.any(dummies):
            predicted = np.where(X_te_imp[dummies] >= 0.5, 1.0, 0.0)
            result['error_rate_categorical'] = float(
                np.mean(predicted != y_te[dummies]))
        return result
    
    def generate_repeated_holdout_report(self):
        """Step 6: mediana [IQR] y media±std por métrica, ranking por métrica.

        Sin ordenación por la mediana del MSE ni ranking único (C32, C35): las
        filas siguen el orden del catálogo y las ordenaciones se listan aparte.
        """
        if not self.repeated_results:
            raise ValueError("Ejecuta run_experiment_repeated_holdout primero")
        agg = self.repeated_results['aggregates']
        rows = []
        for mname, a in agg.items():
            row = {'Método': mname,
                   'Repeticiones': self.repeated_results['n_repeats']}
            for metric in RESULT_METRICS:
                row[f'{metric} Mediana (test)'] = a[f'median_{metric}']
                row[f'{metric} Q1 (test)'] = a[f'q1_{metric}']
                row[f'{metric} Q3 (test)'] = a[f'q3_{metric}']
                row[f'{metric} Media (test)'] = a[f'mean_{metric}']
                row[f'{metric} Std (test)'] = a[f'std_{metric}']
            rows.append(row)
        df = pd.DataFrame(rows)
        print("\n" + "="*100)
        print("AGREGADOS DEL HOLD-OUT 70/30 REPETIDO + OPTUNA (TEST RESERVADO)")
        print("Mediana [Q1, Q3] y media±std por métrica sobre las repeticiones;")
        print("no se promedian medidas de la CV interna. Ordenaciones por métrica:")
        print("="*100)
        for metric, ranking in self.rank_per_metric(agg).items():
            direction = 'mayor mejor' if metric in HIGHER_IS_BETTER else 'menor mejor'
            print(f"  {metric} ({direction}): " +
                  ' < '.join(ranking) if ranking else f"  {metric}: sin valores")

        # Task 9: contrastes sobre las muestras pareadas de 'by_repeat'. Se
        # imprimen APARTE y en pocas líneas: ni columnas nuevas en df, ni
        # ordenación/ranking único, ni figuras (el reporte sigue limpio).
        try:
            import analysis
            tests = analysis.friedman_nemenyi(self.repeated_results['by_repeat'])
            pairs = (analysis.holm_wilcoxon_family(self.repeated_results['by_repeat'])
                     if tests['available'] else {})
        except ImportError as e:
            print(f"\nTests estadísticos no disponibles ({e})")
            return df
        except Exception as e:
            print(f"\nTests estadísticos omitidos ({e})")
            return df
        print("\nTESTS ESTADÍSTICOS (muestras pareadas por repetición; métrica de "
              "contraste DIAGNÓSTICA mse)")
        print("  Primarias del artículo: MAE sobre continuas y tasa de error sobre "
              "categóricas; alineación del default PENDIENTE (pasada post-corrida)")
        if not tests['available']:
            print(f"  Friedman/Nemenyi no aplicables: {tests['reason']}")
            return df
        print(f"  Friedman: chi2={tests['friedman_statistic']:.4f}, "
              f"p={tests['friedman_pvalue']:.4g}, N={tests['n_repeats']}, "
              f"k={len(tests['methods'])}, CD={tests['critical_difference']:.3f}")
        significant = sorted((p, pair) for pair, p in pairs.items()
                             if p < analysis.ALPHA)
        if not significant:
            print(f"  Wilcoxon + Holm: ningún par significativo (p<{analysis.ALPHA})")
        else:
            print(f"  Pares significativos (Wilcoxon + Holm, p<{analysis.ALPHA}): "
                  f"{len(significant)}")
            for p, (a, b) in significant[:5]:
                print(f"    {a} vs {b}: p_adj={p:.4g}")
            if len(significant) > 5:
                print(f"    ... y {len(significant) - 5} más")
        return df

    ## ------------------------------------
    ## 4. Visualización de Resultados del Hold-Out Repetido y Optuna
    ## ------------------------------------

    def plot_repeated_holdout_boxplot(self, save_path=None):
        """
        FIGURA PRINCIPAL (para el paper): boxplot de las métricas de TEST reservado
        por método, sobre todas las repeticiones del hold-out 70/30.
        
        Usa exclusivamente valores evaluados en el 30% de test nunca visto en
        búsqueda ni reentrenamiento. Generado con matplotlib (sin dependencia Optuna).
        """
        if not self.repeated_results:
            raise ValueError("Ejecuta run_experiment_repeated_holdout primero.")
        
        by_repeat = self.repeated_results['by_repeat']
        methods = [m for m, v in by_repeat.items() if len(v) > 0]
        
        # Un panel por métrica del esquema (Task 8), no 3 paneles fijos.
        palette = [COLORS['primary'], COLORS['accent'], COLORS['light_green'],
                   COLORS['warm_brown']]
        ncols = 4
        nrows = int(np.ceil(len(RESULT_METRICS) / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(5 * ncols, 5 * nrows), squeeze=False)
        fig.suptitle('Hold-out 70/30 repetido: métricas sobre TEST reservado',
                     fontsize=15, fontweight='bold', color=COLORS['primary'])

        for ax, metric in zip(axes.flat, RESULT_METRICS):
            data = [_finite_values([v.get(metric) for v in by_repeat[m]])
                    for m in methods]
            # Un método sin celdas que medir (SME_20) no produce una caja vacía.
            bp = ax.boxplot([d if d else [np.nan] for d in data],
                            patch_artist=True, showmeans=True,
                            meanprops=dict(marker='D', markerfacecolor='black',
                                           markersize=5))
            ax.set_xticklabels(methods, rotation=45, ha='right')
            color = palette[list(RESULT_METRICS).index(metric) % len(palette)]
            for patch in bp['boxes']:
                patch.set_facecolor(color)
                patch.set_alpha(0.6)
            direction = 'mayor mejor' if metric in HIGHER_IS_BETTER else 'menor mejor'
            ax.set_title(f'{metric} ({direction})', fontweight='bold')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
        for ax in axes.flat[len(RESULT_METRICS):]:
            ax.set_visible(False)
        
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Figura guardada en: {save_path}")
        plt.show()
        return fig

    def plot_convergence_repetitions(self, metric='mse', save_path=None):
        """
        FIGURA DE JUSTIFICACIÓN METODOLÓGICA: media corrida de la métrica de TEST
        frente al número de repeticiones, con banda de ±1.96·SE (IC 95%).
        
        Permite decidir/justificar si 5, 10 o 30 repeticiones son suficientes
        (¿el resultado se estabiliza?). matplotlib puro, sin Optuna.
        """
        if not self.repeated_results:
            raise ValueError("Ejecuta run_experiment_repeated_holdout primero.")
        
        by_repeat = self.repeated_results['by_repeat']
        methods = [m for m, v in by_repeat.items() if len(v) > 0]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        cmap = plt.get_cmap('tab10')
        
        for i, m in enumerate(methods):
            vals = np.array(_finite_values([v.get(metric) for v in by_repeat[m]]))
            if len(vals) == 0:
                continue
            reps = np.arange(1, len(vals) + 1)
            running_mean = np.cumsum(vals) / reps
            running_se = np.array([vals[:k].std(ddof=1) / np.sqrt(k) if k > 1 else np.nan
                                   for k in reps])
            ax.plot(reps, running_mean, 'o-', color=cmap(i % 10), label=m, linewidth=1.5)
            ax.fill_between(reps, running_mean - 1.96 * running_se,
                            running_mean + 1.96 * running_se,
                            color=cmap(i % 10), alpha=0.15)
        
        ax.set_xlabel('Número de repeticiones (particiones 70/30)')
        ax.set_ylabel(f'Media corrida de {metric.upper()} sobre TEST')
        ax.set_title(f'Convergencia por repetición - {metric.upper()} (banda = IC 95%)',
                     fontweight='bold', color=COLORS['primary'])
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Figura guardada en: {save_path}")
        plt.show()
        return fig

    def _get_study(self, method_name, repeat_idx=-1):
        """Auxiliar: recupera un study concreto de self.studies, o None si no está."""
        if method_name not in self.studies or len(self.studies[method_name]) == 0:
            print(f"Aviso: no hay study en memoria para '{method_name}'; se omite la figura")
            return None
        try:
            study = self.studies[method_name][repeat_idx]
        except (IndexError, TypeError):
            print(f"Aviso: no hay study en memoria para '{method_name}' "
                  f"(índice {repeat_idx}); se omite la figura")
            return None
        if not OPTUNA_AVAILABLE:
            raise RuntimeError("Optuna no disponible.")
        return study

    def plot_optuna_history(self, method_name, repeat_idx=-1, save_path=None):
        """
        DIAGNÓSTICO DE BÚSQUEDA (anexo): historial de optimización de Optuna para un
        método/repetición concretos. Muestra score por trial y mejor score hasta el momento
        → permite justificar que n_trials fue suficiente (la curva se estanca).
        
        Usa plotly/optuna.visualization si está disponible (guarda HTML; PNG si kaleido
        funciona); si no, usa fallback matplotlib construido desde study.trials.
        """
        study = self._get_study(method_name, repeat_idx)
        if study is None:
            return None

        try:
            import plotly
            fig = optuna.visualization.plot_optimization_history(study)
            fig.update_layout(title=f'Historial de optimización - {method_name} '
                                    f'(repetición {repeat_idx})')
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                html_path = os.path.splitext(save_path)[0] + '.html'
                try:
                    fig.write_html(html_path)
                    print(f"Figura interactiva guardada en: {html_path}")
                except Exception as e:
                    print(f"No se pudo guardar HTML: {e}")
                try:
                    fig.write_image(save_path, scale=2)
                    print(f"Figura guardada en: {save_path}")
                except Exception as e:
                    print(f"No se pudo exportar PNG (kaleido): {e}. Use el HTML.")
            return fig
        except ImportError:
            pass
        
        # Fallback matplotlib (no requiere plotly)
        trials = [t for t in study.trials if t.value is not None]
        values = np.array([t.value for t in trials])
        if study.direction == optuna.study.StudyDirection.MAXIMIZE:
            best_so_far = np.maximum.accumulate(values)
        else:
            best_so_far = np.minimum.accumulate(values)
        
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.scatter(range(1, len(values) + 1), values, alpha=0.5, label='Score por trial')
        ax.plot(range(1, len(values) + 1), best_so_far, 'r-o', markersize=3,
                label='Mejor hasta el momento')
        ax.set_xlabel('Trial')
        ax.set_ylabel('Score (CV interno)')
        ax.set_title(f'Historial de optimización - {method_name} '
                     f'(repetición {repeat_idx})', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Figura guardada en: {save_path}")
        plt.show()
        return fig

    def plot_optuna_param_importances(self, method_name, repeat_idx=-1, save_path=None):
        """
        DIAGNÓSTICO INTERNO (no recomendado para el paper): importancia de cada
        hiperparámetro en el score de CV (fANOVA vía optuna.importance).
        Útil para decidir rangos/espacio de búsqueda en corridas futuras.
        """
        study = self._get_study(method_name, repeat_idx)
        if study is None:
            return None

        try:
            importances = optuna.importance.get_param_importances(study)
            names = list(importances.keys())
            imps = list(importances.values())
            
            fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(names))))
            ax.barh(names[::-1], imps[::-1], color=COLORS['primary'], alpha=0.75)
            ax.set_xlabel('Importancia relativa (fANOVA)')
            ax.set_title(f'Importancia de hiperparámetros - {method_name} '
                         f'(repetición {repeat_idx})', fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')
            plt.tight_layout()
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
                print(f"Figura guardada en: {save_path}")
            plt.show()
            return fig
        except Exception as e:
            print(f"No se pudieron calcular importancias para {method_name}: {e}")
            return None
