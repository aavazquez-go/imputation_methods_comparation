"""Catálogo de 15 métodos y comprobación sintética de imputación."""

import contextlib
import io
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from clases import (
    DEEP_IMPUTERS, EXPECTED_METHODS, METHOD_REGISTRY, OLA_CONFIG,
    SEARCH_SPACES, TRANSDUCTIVE_METHODS, AutoencoderImputer, ImputationExperiment,
    TabNetImputer, TorchModelImputer, TransformerImputer, _deep_imputer,
    _lightning_base, ae_latent_dim, import_torch_stack, is_transductive,
    resolve_torch_device, transformer_attention_mask, transformer_d_model,
    transformer_nhead, transformer_token_count,
)

# Parámetros reducidos para que el smoke sea rápido aquí (sin GPU ni librerías
# pesadas); la matriz real usa OLA_CONFIG/DEFAULT_PARAMS en la máquina destino.
FAST_PARAMS = {
    'max_iter': 1,
    'mlp_max_iter': 20,
    'n_estimators': 5,
    'epochs': 1,
    'max_iters': 2,
    'hidden_layer_sizes': (16,),
    'batch_size': 64,
    'early_stopping': 1,
}


class _FakeModule:
    """Emula nn.Module: __getattr__ falla con AttributeError, como en Torch."""

    def __getattr__(self, name):
        raise AttributeError(f'{type(self).__name__} has no attribute {name}')


def fake_torch_stack(tabnet=None):
    """Stack de torch SIMULADO: entra en _build_model sin GPU ni paquetes pesados."""
    nn = SimpleNamespace(
        Module=_FakeModule,
        Linear=MagicMock(),
        Sequential=MagicMock(),
        ReLU=MagicMock(),
        TransformerEncoderLayer=MagicMock(),
        TransformerEncoder=MagicMock(),
    )
    return {
        'torch': SimpleNamespace(nn=nn),
        'pl': SimpleNamespace(LightningModule=_FakeModule),
        'tabnet': tabnet,
    }


class MethodRegistryTests(unittest.TestCase):
    def test_registry_complete(self):
        exp = ImputationExperiment()
        self.assertEqual(set(exp.imputation_methods), set(EXPECTED_METHODS))
        self.assertEqual(len(exp.imputation_methods), 15)
        self.assertEqual(set(METHOD_REGISTRY), set(EXPECTED_METHODS))
        # El catálogo y la marca de las instancias deben concordar (Task 8).
        for name, imputer in exp.imputation_methods.items():
            self.assertEqual(is_transductive(name),
                             is_transductive(imputer=imputer))
        self.assertEqual(TRANSDUCTIVE_METHODS, frozenset(
            name for name in EXPECTED_METHODS if is_transductive(name)))

    def test_fit_impute_smoke(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(200, 6))
        missing_mask = rng.random(X.shape) < 0.2
        X_missing = X.copy()
        X_missing[missing_mask] = np.nan
        exp = ImputationExperiment()

        for name in EXPECTED_METHODS:
            with self.subTest(method=name):
                imputer = exp._build_imputer_with_params(name, FAST_PARAMS)
                if name in DEEP_IMPUTERS:
                    # El catálogo apunta a la arquitectura real, no a un placeholder.
                    self.assertIsInstance(imputer, DEEP_IMPUTERS[name])
                # Los adaptadores imprimen su progreso y sklearn avisa de no
                # convergencia con iteraciones tan cortas: silenciar el smoke.
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter('ignore')
                    imputed = imputer.fit_transform(X_missing)
                self.assertEqual(imputed.shape, X_missing.shape)
                self.assertFalse(np.isnan(imputed).any(), f'{name} deja NaN')
                np.testing.assert_allclose(
                    imputed[~missing_mask], X_missing[~missing_mask],
                    err_msg=f'{name} altera celdas observadas')


class DeepMethodWiringTests(unittest.TestCase):
    """Cobertura sin Torch/GPU: funciones puras y cableado del adaptador."""

    def test_ae_latent_dim_is_a_bottleneck(self):
        theta = OLA_CONFIG['ae_theta']
        for p in (1, 6, 83):
            latent = ae_latent_dim(p, theta)
            self.assertGreaterEqual(latent, 1)
            self.assertLessEqual(latent, p)
            if p > theta ** 2:
                # θ²·pₜ <= p: cuello de botella, nunca sobrecompleto
                self.assertLessEqual(theta ** 2 * latent, p + 1e-9)
        self.assertEqual(ae_latent_dim(1, theta), 1)
        self.assertEqual(ae_latent_dim(83, theta), int(83 / theta ** 2))
        self.assertEqual(ae_latent_dim(6), ae_latent_dim(6, theta))

    def test_transformer_tokens_nhead_and_attention_mask(self):
        p, n, heads = 6, 3, OLA_CONFIG['transformer_nhead']
        self.assertEqual(transformer_token_count(p), p)
        d_model = transformer_d_model(p, heads)
        self.assertGreaterEqual(d_model, p)
        self.assertEqual(d_model % heads, 0)
        self.assertEqual(transformer_nhead(d_model, heads), heads)
        self.assertEqual(transformer_nhead(7, heads), 1)  # divisor válido

        observed = np.array([
            [True, False, True, True, True, True],
            [True, True, True, True, True, True],
            [True, True, True, False, True, True],
        ])
        mask = transformer_attention_mask(observed, heads)
        self.assertEqual(mask.shape, (n * heads, p, p))
        # Claves ausentes enmascaradas, consultas de todas las variables activas
        self.assertTrue(np.isneginf(mask[0, :, 1]).all())
        self.assertTrue(np.isneginf(mask[2 * heads, :, 3]).all())
        self.assertFalse(np.isneginf(mask[0, :, 0]).any())
        self.assertFalse(np.isneginf(mask[heads:2 * heads]).any())
        self.assertEqual(np.count_nonzero(np.isneginf(mask[0])), p)

    def test_torch_stack_import_is_guarded_here(self):
        stack = import_torch_stack()
        self.assertEqual(set(stack), {'torch', 'pl', 'tabnet'})
        try:
            import torch  # noqa: F401
        except ImportError:
            self.assertIsNone(stack['torch'])
            self.assertIsNone(stack['pl'])
            self.assertIsNone(stack['tabnet'])

    def test_resolve_torch_device_with_mocked_stack(self):
        with patch('clases.import_torch_stack',
                   return_value={'torch': None, 'pl': None, 'tabnet': None}):
            self.assertIsNone(resolve_torch_device())
            self.assertIsNone(resolve_torch_device('cuda'))
        cuda = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        cpu = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch('clases.import_torch_stack',
                   return_value={'torch': cuda, 'pl': None, 'tabnet': None}):
            self.assertEqual(resolve_torch_device(), 'cuda')
            self.assertEqual(resolve_torch_device('cpu'), 'cpu')
        with patch('clases.import_torch_stack',
                   return_value={'torch': cpu, 'pl': None, 'tabnet': None}):
            self.assertEqual(resolve_torch_device(), 'cpu')

    def test_transformer_build_model_uses_outer_layers(self):
        # Con torch simulado se entra en _build_model: aquí se escapó el
        # AttributeError de self.layers dentro de la clase anidada.
        for layers in (2, 3):
            stack = fake_torch_stack()
            imputer = TransformerImputer(layers=layers, nhead=4)
            model = imputer._build_model(stack, n_features=6)
            self.assertIsInstance(model, _FakeModule)
            nn = stack['torch'].nn
            self.assertEqual(nn.TransformerEncoder.call_args.kwargs['num_layers'], layers)
            nhead = nn.TransformerEncoderLayer.call_args.kwargs['nhead']
            d_model = nn.TransformerEncoderLayer.call_args.kwargs['d_model']
            self.assertGreater(nhead, 1)  # atención multi-cabeza real
            self.assertEqual(d_model % nhead, 0)
            self.assertEqual(nn.Linear.call_args_list[0].args, (1, d_model))

    def test_deep_build_models_with_fake_torch_stack(self):
        # Las 3 arquitecturas se construyen con el stack simulado (DAE, VAE,
        # Transformer y la rama TabNet real vía pytorch-tabnet simulado).
        cases = [(AutoencoderImputer, {'variant': 'dae'}, None),
                 (AutoencoderImputer, {'variant': 'vae'}, None),
                 (TransformerImputer, {}, None),
                 (TabNetImputer, {}, MagicMock())]
        for cls, cfg, tabnet in cases:
            with self.subTest(cls=cls.__name__, **cfg):
                stack = fake_torch_stack(tabnet=tabnet)
                model = cls(**cfg)._build_model(stack, n_features=6)
                self.assertIsInstance(model, _FakeModule)
        self.assertEqual(cases[-1][2].call_args.kwargs['n_steps'], 3)

    def test_lightning_module_is_the_model_base(self):
        marker = type('LightningModule', (), {})
        nn_module = type('Module', (), {})
        self.assertIs(_lightning_base({'torch': SimpleNamespace(nn=SimpleNamespace(Module=nn_module)),
                                      'pl': None}), nn_module)
        self.assertIs(_lightning_base({'torch': SimpleNamespace(),
                                      'pl': SimpleNamespace(LightningModule=marker)}), marker)

    def test_deep_catalog_keys_point_to_real_classes(self):
        self.assertEqual(set(DEEP_IMPUTERS), {'autoencoder', 'transformer', 'tabnet'})
        self.assertTrue(set(DEEP_IMPUTERS) <= set(EXPECTED_METHODS))
        self.assertEqual(DEEP_IMPUTERS['autoencoder'], AutoencoderImputer)
        self.assertEqual(DEEP_IMPUTERS['transformer'], TransformerImputer)
        self.assertEqual(DEEP_IMPUTERS['tabnet'], TabNetImputer)
        exp = ImputationExperiment()
        for name, cls in DEEP_IMPUTERS.items():
            imputer = exp._build_imputer_with_params(name, {})
            self.assertIsInstance(imputer, cls)
            self.assertIsInstance(imputer, TorchModelImputer)
            self.assertEqual(imputer.family, name)
            # Task 8: fit/transform separados => NO transductivos. Antes la
            # marca True abría rutas de fuga en evaluate_imputation_method y
            # _evaluate_imputation_on_data (minor diferido de la Task 7).
            self.assertFalse(is_transductive(imputer=imputer))
            self.assertFalse(is_transductive(name))
        with self.assertRaises(NotImplementedError):
            TorchModelImputer()._build_model(import_torch_stack(), 3)

    def test_deep_imputer_wiring_and_branches(self):
        exp = ImputationExperiment()
        dae = exp._build_imputer_with_params('autoencoder', {})
        self.assertEqual(dae.variant, OLA_CONFIG['ae_variant'])
        self.assertEqual(dae.theta, OLA_CONFIG['ae_theta'])
        self.assertEqual(dae.lr, OLA_CONFIG['ae_lr'])
        self.assertEqual(dae.weight_decay, OLA_CONFIG['ae_weight_decay'])
        self.assertEqual(dae.early_stopping, OLA_CONFIG['ae_early_stopping'])
        self.assertEqual(dae.seed, exp.random_state)
        self.assertEqual(dae.device, OLA_CONFIG['device'])
        # DAE y VAE son ramas distintas de la misma clave del catálogo
        vae = exp._build_imputer_with_params('autoencoder',
                                             {'variant': 'vae', 'epochs': 3})
        self.assertEqual(vae.variant, 'vae')
        self.assertEqual(vae.epochs, 3)
        self.assertEqual(vae._forward(lambda x: (x, x, x), None, None)[1].keys(),
                         {'mu', 'logvar'})
        sentinel = object()
        recon, aux = dae._forward(lambda x: x, sentinel, None)
        self.assertIs(recon, sentinel)
        self.assertEqual(aux, {})
        # Configuración del transformer/tabnet y helper _deep_imputer
        tr = exp._build_imputer_with_params('transformer', {'nhead': 2})
        self.assertEqual(tr.nhead, 2)
        tb = exp._build_imputer_with_params('tabnet', {'tabnet_n_steps': 5})
        self.assertEqual(tb.tabnet_n_steps, 5)
        helper = _deep_imputer(TabNetImputer, {'epochs': 3, 'tabnet_n_a': 4}, 7)
        self.assertIsInstance(helper, TabNetImputer)
        self.assertEqual((helper.epochs, helper.tabnet_n_a, helper.seed), (3, 4, 7))
        # La rama TabNet real propaga la pérdida de sparsidad al entrenamiento
        helper.tabnet_active_ = True
        recon, aux = helper._forward(lambda x: (x, 2.0), sentinel, None)
        self.assertIs(recon, sentinel)
        self.assertEqual(aux, {'m_loss': 2.0})
        # Los espacios de Optuna exponen las ramas de arquitectura
        self.assertIn('variant', [s[0] for s in SEARCH_SPACES['autoencoder']])
        self.assertIn('nhead', [s[0] for s in SEARCH_SPACES['transformer']])
        self.assertIn('tabnet_n_steps', [s[0] for s in SEARCH_SPACES['tabnet']])

    @patch('clases.import_torch_stack',
           return_value={'torch': None, 'pl': None, 'tabnet': None})
    def test_torch_free_path_is_a_documented_degradation(self, _stack):
        # Mock explícito: la degradación se prueba también en la máquina destino
        # (donde torch SÍ está instalado), sin depender del entorno.
        X = np.array([[1.0, np.nan, 3.0], [2.0, 5.0, np.nan]])
        exp = ImputationExperiment()
        imputer = exp._build_imputer_with_params('tabnet', {})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            imputer.fit(X)
        self.assertIn('DEGRADACIÓN', buf.getvalue())
        self.assertIn('tabnet', buf.getvalue())
        self.assertIsNone(imputer.model_)
        self.assertIsNone(imputer.device_)
        out = imputer.transform(X)
        self.assertFalse(np.isnan(out).any())
        np.testing.assert_allclose(out[~np.isnan(X)], X[~np.isnan(X)])
