"""Guardia de regresión del orden de importación Triton/TensorFlow (Task 14).

En la máquina destino (Python 3.13, TF 2.21, torch + pytorch-lightning ->
triton transitivo) cargar Triton DESPUÉS de TensorFlow aborta el proceso con
``Option 'bitcode-mdindex-threshold' registered more than once!``. La solución
es la precarga de ``import_torch_stack()`` en ``clases.py``, antes de TF.

Aquí no hay torch: el test de orden (sobre el código fuente) corre siempre y
el test de subprocess se omite limpiamente. En destino ambos corren.
"""

import importlib.util
import os
import re
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(ROOT, "clases.py")

HAS_TORCH_STACK = all(
    importlib.util.find_spec(name) is not None
    for name in ("torch", "pytorch_lightning")
)


class TritonImportOrderTests(unittest.TestCase):
    def test_preload_comes_before_tensorflow_in_source(self):
        """La precarga a nivel de módulo debe estar ANTES de import tensorflow."""
        with open(SOURCE, encoding="utf-8") as f:
            src = f.read()
        preload = re.search(r"^import_torch_stack\(\)$", src, re.MULTILINE)
        tf_import = re.search(r"^\s*import tensorflow as tf$", src, re.MULTILINE)
        self.assertIsNotNone(preload, "falta la precarga import_torch_stack() a nivel de módulo")
        self.assertIsNotNone(tf_import, "falta el import de TensorFlow en clases.py")
        self.assertLess(preload.start(), tf_import.start(),
                        "import_torch_stack() debe ejecutarse antes que import tensorflow")
        # El motivo del orden debe seguir documentado junto a la precarga.
        context = src[max(0, preload.start() - 700):preload.start()]
        self.assertIn("Triton", context)
        self.assertIn("TF 2.21", context)

    @unittest.skipUnless(HAS_TORCH_STACK,
                         "requiere torch y pytorch-lightning (máquina destino)")
    def test_tf_then_torch_stack_does_not_abort(self):
        """Secuencia que abortaba: tras importar clases (precarga), TF + stack."""
        # Ojo: `import tensorflow as tf` SIN el `import clases` previo sigue
        # abortando en destino; la precarga de clases.py es justamente la que
        # hace seguro este orden. Se usa un subprocess porque el aborto es un
        # SIGABRT de LLVM, no una excepción capturable por unittest.
        code = ("import clases; "
                "import tensorflow as tf; "
                "from clases import import_torch_stack; "
                "import_torch_stack(); "
                "print('ok')")
        env = dict(os.environ)
        env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0,
                         f"la secuencia abortó (rc={proc.returncode}).\n"
                         f"stdout: {proc.stdout}\nstderr: {proc.stderr}")
        self.assertIn("ok", proc.stdout)


if __name__ == "__main__":
    unittest.main()
