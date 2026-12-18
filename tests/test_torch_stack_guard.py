"""Guarda ampliada de `import_torch_stack()` (ola final de fixes).

Un stack torch/PL/triton PARCIALMENTE instalado en destino puede fallar con
`OSError`/`RuntimeError` en el import, no sólo con `ImportError`. Como
`clases.py` precarga `import_torch_stack()` ANTES de TensorFlow para evitar el
aborto Triton/LLVM, una excepción no capturada mataría `import clases` y con
ello `--dry-run`, `--smoke`, la suite y la matriz. Se simulan esos fallos con
`__import__` y `sys.modules`: sin torch, sin GPU y sin dataset.
"""

import builtins
import contextlib
import io
import os
import sys
import types
import unittest
from unittest.mock import patch

import clases

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def import_con_fallo(nombre, *args, **kwargs):
    """Sustituye el import de `nombre` por una excepción de biblioteca rota."""
    real = builtins.__import__
    def _fallido(name, *a, **kw):
        if name == nombre or name.startswith(nombre + "."):
            raise OSError("libtorch_global_deps.so: no se puede abrir")
        return real(name, *a, **kw)
    return _fallido


class TorchStackGuardTests(unittest.TestCase):
    def test_oserror_en_torch_degrada_sin_matar_import_clases(self):
        with patch("builtins.__import__", side_effect=import_con_fallo("torch")), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            stack = clases.import_torch_stack()
        self.assertEqual(stack, {"torch": None, "pl": None, "tabnet": None})
        self.assertIn("[DEGRADACIÓN] stack torch no disponible", out.getvalue())
        self.assertIn("OSError", out.getvalue())
        self.assertIsNone(clases.resolve_torch_device(stack=stack))

    def test_runtimeerror_en_torch_degrada(self):
        real = builtins.__import__
        def _runtime(name, *a, **kw):
            if name == "torch":
                raise RuntimeError("CUDA initialized twice / Triton roto")
            return real(name, *a, **kw)
        with patch("builtins.__import__", side_effect=_runtime), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            stack = clases.import_torch_stack()
        self.assertEqual(stack, {"torch": None, "pl": None, "tabnet": None})
        self.assertIn("RuntimeError", out.getvalue())

    def test_fallos_parciales_de_pl_y_tabnet_conservan_torch(self):
        """Con torch disponible, PL/TabNet rotos NO derriban el stack."""
        falso_torch = types.ModuleType("torch")
        falso_torch.nn = types.SimpleNamespace(Module=object)
        with patch.dict(sys.modules, {"torch": falso_torch}), \
                patch("builtins.__import__",
                      side_effect=import_con_fallo("pytorch_lightning")), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            stack = clases.import_torch_stack()
        self.assertIs(stack["torch"], falso_torch)
        self.assertIsNone(stack["pl"])
        self.assertIn("[DEGRADACIÓN] pytorch_lightning no disponible", out.getvalue())

        with patch.dict(sys.modules, {"torch": falso_torch}), \
                patch("builtins.__import__",
                      side_effect=import_con_fallo("pytorch_tabnet.tab_network")), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            stack = clases.import_torch_stack()
        self.assertIs(stack["torch"], falso_torch)
        self.assertIsNone(stack["tabnet"])
        self.assertIn("[DEGRADACIÓN] pytorch_tabnet no disponible", out.getvalue())

    def test_preload_sigue_antes_de_tensorflow(self):
        """No deshacer el fix del aborto Triton/LLVM (test_triton_import_order)."""
        src = open(os.path.join(ROOT, "clases.py"), encoding="utf-8").read()
        self.assertLess(src.index("\nimport_torch_stack()\n"),
                        src.index("\n    import tensorflow as tf"))
        self.assertIn("except Exception as exc", src)


if __name__ == "__main__":
    unittest.main()
