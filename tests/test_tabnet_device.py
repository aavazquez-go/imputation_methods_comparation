"""Device de `group_attention_matrix` en el adaptador TabNet (stack simulado).

`pytorch_tabnet` 4.1.0 guarda `TabNetEncoder.group_attention_matrix` como
atributo tensor PLANO, no con `register_buffer`: `model.to(self.device_)` en
`TorchModelImputer.fit` mueve parámetros/buffers registrados pero deja esa
matriz en CPU, y `torch.matmul(M, self.group_attention_matrix)` falla con
«Expected all tensors to be on the same device ... cuda:0 and cpu!».

Aquí se reproduce el mismatch SIN torch real, GPU ni dataset: stack torch/
tabnet simulado (`MagicMock`/`SimpleNamespace`), un tensor falso con `.device`
y `.to()`, y un `TabNetNoEmbeddings` falso cuyo encoder exige el mismo device
que `x`. Se comprueba que `_TabNet.forward` sincroniza la matriz ANTES de
llamar a `self.net(x)`, con guardas para stacks sin el atributo.
"""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

import clases
from clases import (
    DEEP_IMPUTERS, EXPECTED_METHODS, AutoencoderImputer, TabNetImputer,
    TransformerImputer,
)


def _device(kind, index=None):
    """Imita `torch.device`: `.type` es str, como en el tensor real."""
    return SimpleNamespace(type=kind, index=index)


class _FakeTensor:
    """Tensor falso: registra las llamadas a `.to()` y el device resultante."""

    def __init__(self, device):
        self.device = device
        self.to_calls = []

    def to(self, device):
        self.to_calls.append(device)
        return _FakeTensor(device)

    def reshape(self, *shape):
        return self  # suficiente para el reshape de tokens del Transformer


class _FakeModule:
    """Emula `nn.Module`: `.to()` NO mueve atributos tensor planos."""

    training = False

    def __init__(self):
        self.to_calls = []

    def __getattr__(self, name):
        raise AttributeError(f'{type(self).__name__} has no attribute {name}')

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def to(self, device):
        self.to_calls.append(device)
        return self


class _FakeTabNetNet:
    """`TabNetNoEmbeddings` simulado (posee `.encoder.group_attention_matrix`)."""

    def __init__(self, matrix_device=None, with_encoder=True, with_matrix=True):
        self.recon = object()
        self.m_loss = 0.25
        self.calls = 0
        self.seen_matrix_device = None
        self.matrix = _FakeTensor(matrix_device or _device('cpu'))
        if with_encoder:
            self.encoder = SimpleNamespace()
            if with_matrix:
                self.encoder.group_attention_matrix = self.matrix

    def __call__(self, x):
        self.calls += 1
        matrix = getattr(getattr(self, 'encoder', None),
                         'group_attention_matrix', None)
        self.seen_matrix_device = getattr(matrix, 'device', None)
        # El matmul de TabNetEncoder.forward (tab_network.py:179, v4.1.0).
        if (self.seen_matrix_device is not None
                and getattr(x, 'device', None) is not None
                and self.seen_matrix_device != x.device):
            raise RuntimeError('Expected all tensors to be on the same device, '
                               'but found at least two devices, cuda:0 and cpu!')
        return self.recon, self.m_loss


def _fake_stack(tabnet=None):
    """Stack torch SIMULADO: entra en `_build_model` sin GPU ni torch real."""
    seq = MagicMock()
    seq.return_value.return_value.chunk.return_value = ('mu', 'logvar')
    nn = SimpleNamespace(Module=_FakeModule, Linear=MagicMock(),
                         Sequential=seq, ReLU=MagicMock(),
                         TransformerEncoderLayer=MagicMock(),
                         TransformerEncoder=MagicMock())
    return {
        'torch': SimpleNamespace(nn=nn, from_numpy=MagicMock(),
                                 relu=MagicMock(), sigmoid=MagicMock()),
        'pl': SimpleNamespace(LightningModule=_FakeModule),
        'tabnet': tabnet,
    }


class TabNetDeviceTests(unittest.TestCase):
    def _build(self, net):
        kwargs = {}

        def factory(**params):
            kwargs.update(params)
            return net

        imputer = TabNetImputer()
        model = imputer._build_model(_fake_stack(factory), n_features=6)
        return imputer, model, kwargs

    def test_stack_simulado_reproduce_el_mismatch_sin_el_adaptador(self):
        """Sin sincronizar, el encoder falso falla igual que en destino."""
        net = _FakeTabNetNet(_device('cpu'))
        x = _FakeTensor(_device('cuda', 0))
        with self.assertRaisesRegex(RuntimeError, 'cuda:0 and cpu'):
            net(x)

    def test_adaptador_mueve_la_matriz_antes_del_forward(self):
        cuda, cpu = _device('cuda', 0), _device('cpu')
        net = _FakeTabNetNet(cpu)
        matrix = net.encoder.group_attention_matrix
        imputer, model, kwargs = self._build(net)
        self.assertTrue(imputer.tabnet_active_)
        self.assertEqual(kwargs['input_dim'], 6)
        self.assertEqual(kwargs['n_steps'], 3)

        # Como en TorchModelImputer.fit: .to() mueve params/buffers, NO la
        # matriz plana; ésta sigue en CPU justo antes del forward.
        self.assertIs(model.to('cuda'), model)
        self.assertEqual(model.to_calls, ['cuda'])
        self.assertIs(net.encoder.group_attention_matrix, matrix)
        self.assertIs(matrix.device, cpu)

        x = _FakeTensor(cuda)
        recon, aux = imputer._forward(model, x, None)
        self.assertIs(recon, net.recon)
        self.assertEqual(aux, {'m_loss': net.m_loss})
        self.assertEqual(matrix.to_calls, [cuda])
        self.assertIs(net.encoder.group_attention_matrix.device, cuda)
        self.assertIs(net.seen_matrix_device, cuda)  # ya movida AL ENTRAR
        self.assertEqual(net.calls, 1)

        # El segundo forward no vuelve a copiar (device ya coincide).
        imputer._forward(model, x, None)
        self.assertEqual(matrix.to_calls, [cuda])
        self.assertEqual(net.calls, 2)

    def test_mismo_device_no_toca_la_matriz(self):
        cuda = _device('cuda', 0)
        net = _FakeTabNetNet(cuda)
        matrix = net.encoder.group_attention_matrix
        imputer, model, _ = self._build(net)
        imputer._forward(model, _FakeTensor(cuda), None)
        self.assertIs(net.encoder.group_attention_matrix, matrix)
        self.assertEqual(matrix.to_calls, [])
        self.assertIs(net.seen_matrix_device, cuda)

    def test_sin_atributo_no_rompe_el_forward(self):
        cuda = _device('cuda', 0)
        for with_encoder, with_matrix in ((False, False), (True, False)):
            with self.subTest(with_encoder=with_encoder,
                              with_matrix=with_matrix):
                net = _FakeTabNetNet(_device('cpu'), with_encoder, with_matrix)
                imputer, model, _ = self._build(net)
                recon, aux = imputer._forward(model, _FakeTensor(cuda), None)
                self.assertIs(recon, net.recon)
                self.assertEqual(aux, {'m_loss': net.m_loss})
                self.assertEqual(net.matrix.to_calls, [])

    def test_magicmock_como_tabnet_no_rompe_ni_dispara_copias(self):
        """MagicMock crea atributos inexistentes: la guarda de .device lo evita."""
        net = MagicMock()
        net.return_value = ('recon', 0.5)
        imputer, model, _ = self._build(net)
        recon, aux = imputer._forward(model, _FakeTensor(_device('cuda', 0)),
                                      None)
        self.assertEqual(recon, 'recon')
        self.assertEqual(aux, {'m_loss': 0.5})
        net.encoder.group_attention_matrix.to.assert_not_called()

    def test_fix_no_importa_torch_a_nivel_de_modulo(self):
        self.assertFalse(hasattr(clases, 'torch'))
        self.assertEqual(set(clases.import_torch_stack()),
                         {'torch', 'pl', 'tabnet'})

    def test_otras_claves_deep_y_catalogo_intactos(self):
        self.assertEqual(set(DEEP_IMPUTERS),
                         {'autoencoder', 'transformer', 'tabnet'})
        self.assertEqual(DEEP_IMPUTERS['autoencoder'], AutoencoderImputer)
        self.assertEqual(DEEP_IMPUTERS['transformer'], TransformerImputer)
        self.assertEqual(DEEP_IMPUTERS['tabnet'], TabNetImputer)
        self.assertEqual(len(EXPECTED_METHODS), 15)
        self.assertTrue(set(DEEP_IMPUTERS) <= set(EXPECTED_METHODS))

        x = _FakeTensor(_device('cuda', 0))
        observed = np.ones((2, 6), dtype=bool)
        for cls, cfg in ((AutoencoderImputer, {'variant': 'dae'}),
                         (AutoencoderImputer, {'variant': 'vae'}),
                         (TransformerImputer, {})):
            with self.subTest(cls=cls.__name__, **cfg):
                stack = _fake_stack()
                imputer = cls(**cfg)
                imputer.stack_ = stack
                imputer.device_ = 'cpu'
                model = imputer._build_model(stack, n_features=6)
                self.assertIsInstance(model, _FakeModule)
                self.assertFalse(getattr(imputer, 'tabnet_active_', False))
                imputer._forward(model, x, observed)
                self.assertEqual(x.to_calls, [])  # sin sync en otras arquitecturas

    def test_rama_degradada_de_tabnet_sigue_intacta(self):
        imputer = TabNetImputer()
        with contextlib.redirect_stdout(io.StringIO()):
            model = imputer._build_model(_fake_stack(), n_features=6)
        self.assertFalse(imputer.tabnet_active_)
        self.assertIsInstance(model, _FakeModule)
        sentinel = _FakeTensor(_device('cpu'))
        recon, aux = imputer._forward(model, sentinel, None)
        self.assertEqual(aux, {})
        self.assertIsNotNone(recon)
        self.assertEqual(sentinel.to_calls, [])


if __name__ == '__main__':
    unittest.main()
