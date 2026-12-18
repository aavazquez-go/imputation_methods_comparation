"""Modo driver 550 (CUDA 12.4): CPU explícito y automático, sin reinstalación.

Con driver 550.163.01, TF 2.21 (cu12.5, >= 555.42.02) y torch +cu132
(CUDA 13.2, >= 580) ven el dispositivo pero CUDA NO inicializa: ``gain``
revienta con ``cudaGetDevice() failed`` y los 3 métodos Torch con
``The NVIDIA driver on your system is too old (found version 12040)``.
Aquí se simulan ambos stacks (sin torch real, sin GPU, sin dataset) y se
comprueba la degradación, el aviso único, el respeto a `cpu`, la cobertura
de la guía/requerimientos/presupuesto y que la precarga previa a TF sigue.
"""

import contextlib
import importlib.util
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import clases
import imputation_experiment_optuna as script

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUIA = os.path.join(ROOT, "GUIA_EJECUCION_REVISION02.md")
REQS = os.path.join(ROOT, "requeriments.txt")
PRESUPUESTO = os.path.join(ROOT, "docs", "presupuesto_computacional.md")
CLASES_SRC = os.path.join(ROOT, "clases.py")
SCRIPT_SRC = os.path.join(ROOT, "imputation_experiment_optuna.py")
DRIVER_ERROR = "The NVIDIA driver on your system is too old (found version 12040)"


def leer(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def stack_torch(available=True, init=None, zeros=None):
    """Stack torch simulado: `cuda.init` y/o `zeros(1, device='cuda')` fallan."""
    cuda = SimpleNamespace(is_available=lambda: available)
    if init is not None:
        cuda.init = init
    torch = SimpleNamespace(cuda=cuda)
    if zeros is not None:
        torch.zeros = zeros
    return {"torch": torch, "pl": None, "tabnet": None}


def falla(exc):
    def _falla(*args, **kwargs):
        raise exc
    return _falla


def fake_tf(gpus=("GPU:0",), probe_exc=None, hide_exc=None):
    """TF simulado: el sondeo en /GPU:0 y el ocultado pueden fallar."""
    return SimpleNamespace(
        config=SimpleNamespace(
            list_physical_devices=MagicMock(return_value=list(gpus)),
            set_visible_devices=MagicMock(side_effect=hide_exc),
            experimental=SimpleNamespace(set_memory_growth=MagicMock()),
        ),
        device=MagicMock(return_value=contextlib.nullcontext()),
        zeros=MagicMock(side_effect=probe_exc),
    )


def importar_script_con_tf(falso, nombre):
    """Reejecuta el bloque TF de importación del script con `tensorflow` falso."""
    spec = importlib.util.spec_from_file_location(nombre, SCRIPT_SRC)
    modulo = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"tensorflow": falso, nombre: modulo}), \
            contextlib.redirect_stdout(io.StringIO()) as out:
        spec.loader.exec_module(modulo)
    return modulo, out.getvalue()


class TorchDevice550Tests(unittest.TestCase):
    def setUp(self):
        p = patch("clases._TORCH_DEVICE_WARNED", False)
        p.start()
        self.addCleanup(p.stop)

    def test_auto_y_cuda_explicito_degradan_a_cpu_si_init_falla(self):
        stack = stack_torch(init=falla(RuntimeError(DRIVER_ERROR)))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(clases.resolve_torch_device(stack=stack), "cpu")
            self.assertEqual(clases.resolve_torch_device("cuda", stack), "cpu")
            self.assertEqual(clases.resolve_torch_device("cuda:0", stack), "cpu")

    def test_aviso_unico_con_texto_de_driver_insuficiente(self):
        stack = stack_torch(init=falla(RuntimeError(DRIVER_ERROR)))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            for _ in range(3):
                self.assertEqual(clases.resolve_torch_device(stack=stack), "cpu")
        texto = out.getvalue()
        self.assertEqual(texto.count("[DEGRADACIÓN]"), 1)
        self.assertIn("driver NVIDIA insuficiente", texto)
        self.assertIn("CUDA", texto)
        self.assertIn("CPU explícito", texto)
        self.assertIn(DRIVER_ERROR, texto)

    def test_fallo_del_tensor_cuda_tambien_degrada(self):
        stack = stack_torch(zeros=falla(OSError("libcuda.so: driver insuficiente")))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(clases.resolve_torch_device(stack=stack), "cpu")
        self.assertIn("driver NVIDIA insuficiente", out.getvalue())

    def test_cpu_explicito_se_respeta_sin_sondeo_ni_aviso(self):
        init = MagicMock(side_effect=RuntimeError(DRIVER_ERROR))
        stack = stack_torch(init=init)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(clases.resolve_torch_device("cpu", stack), "cpu")
            self.assertEqual(clases.resolve_torch_device("mps", stack), "mps")
        init.assert_not_called()
        self.assertNotIn("[DEGRADACIÓN]", out.getvalue())

    def test_none_sin_torch_sigue_igual(self):
        stack = {"torch": None, "pl": None, "tabnet": None}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertIsNone(clases.resolve_torch_device(stack=stack))
            self.assertIsNone(clases.resolve_torch_device("cuda", stack))
        self.assertNotIn("[DEGRADACIÓN]", out.getvalue())

    def test_cuda_inicializa_de_verdad_se_conserva(self):
        init = MagicMock()
        zeros = MagicMock()
        stack = stack_torch(init=init, zeros=zeros)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(clases.resolve_torch_device(stack=stack), "cuda")
            self.assertEqual(clases.resolve_torch_device("cuda:0", stack), "cuda:0")
        init.assert_called()
        zeros.assert_called_with(1, device="cuda")
        self.assertNotIn("[DEGRADACIÓN]", out.getvalue())
        sin_gpu = stack_torch(available=False, init=falla(RuntimeError("no")))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(clases.resolve_torch_device(stack=sin_gpu), "cpu")
        self.assertNotIn("[DEGRADACIÓN]", out.getvalue())

    @unittest.skipUnless(getattr(clases, "TF_AVAILABLE", False),
                         "requiere TensorFlow importado en clases")
    def test_resolve_no_toca_la_config_de_tf(self):
        stack = stack_torch(init=falla(RuntimeError(DRIVER_ERROR)))
        with patch.object(clases.tf.config, "set_visible_devices") as visibles, \
                patch.object(clases.tf.config.experimental,
                             "set_memory_growth") as growth, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(clases.resolve_torch_device(stack=stack), "cpu")
        visibles.assert_not_called()
        growth.assert_not_called()


class TfProbe550Tests(unittest.TestCase):
    def test_probe_fallido_oculta_gpu_y_aviso_gain_cpu(self):
        falso = fake_tf(probe_exc=RuntimeError(
            "cudaGetDevice() failed. Status: CUDA driver version is insufficient "
            "for CUDA runtime version"))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            gpus = script.configure_tf_gpu(falso)
        self.assertEqual(gpus, [])
        falso.config.set_visible_devices.assert_called_once_with([], "GPU")
        falso.device.assert_called_once_with("/GPU:0")
        self.assertIn("[AVISO] driver insuficiente; GAIN en CPU", out.getvalue())
        self.assertIn("cudaGetDevice() failed", out.getvalue())

    def test_probe_correcto_no_oculta_la_gpu(self):
        falso = fake_tf(gpus=("GPU:0", "GPU:1"))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            gpus = script.configure_tf_gpu(falso)
        self.assertEqual(gpus, ["GPU:0", "GPU:1"])
        falso.config.set_visible_devices.assert_not_called()
        self.assertNotIn("driver insuficiente", out.getvalue())

    def test_sin_gpu_visible_no_hay_sondeo(self):
        falso = fake_tf(gpus=())
        self.assertEqual(script.configure_tf_gpu(falso), [])
        falso.zeros.assert_not_called()
        falso.config.set_visible_devices.assert_not_called()

    def test_ocultado_que_falla_no_impide_el_aviso(self):
        falso = fake_tf(probe_exc=RuntimeError("driver insuficiente"),
                        hide_exc=RuntimeError(
                            "Visible devices cannot be modified after being initialized"))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(script.configure_tf_gpu(falso), [])
        self.assertIn("[AVISO] driver insuficiente; GAIN en CPU", out.getvalue())
        self.assertIn("no se pudo ocultar la GPU", out.getvalue())

    def test_bloque_de_importacion_con_tf_fallido(self):
        """Con TF simulado: se oculta la GPU y NO se llama set_memory_growth."""
        falso = fake_tf(probe_exc=RuntimeError("cudaGetDevice() failed"))
        modulo, salida = importar_script_con_tf(falso, "_driver550_script_fallo")
        self.assertEqual(modulo.gpus, [])
        falso.config.set_visible_devices.assert_called_once_with([], "GPU")
        falso.config.experimental.set_memory_growth.assert_not_called()
        self.assertIn("[AVISO] driver insuficiente; GAIN en CPU", salida)

    def test_bloque_de_importacion_con_tf_sano(self):
        """Con CUDA usable: GPU visible y set_memory_growth tras el sondeo."""
        falso = fake_tf()
        modulo, salida = importar_script_con_tf(falso, "_driver550_script_ok")
        self.assertEqual(modulo.gpus, ["GPU:0"])
        falso.config.set_visible_devices.assert_not_called()
        falso.config.experimental.set_memory_growth.assert_called_once_with("GPU:0", True)
        self.assertNotIn("[AVISO] driver insuficiente", salida)


class Documentacion550Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guia = leer(GUIA)
        cls.reqs = leer(REQS)
        cls.presupuesto = leer(PRESUPUESTO)

    def test_guia_corregida_y_troubleshooting_con_los_dos_sintomas(self):
        self.assertNotIn("driver de la rama 550 compatible con el stack", self.guia)
        prerreq = self.guia[self.guia.index("## 1."):self.guia.index("## 2.")]
        for dato in ("550.163.01", "CUDA 12.4", "555.42.02", "580",
                     "No hace falta reinstalar"):
            self.assertIn(dato, prerreq)
        s8 = self.guia[self.guia.index("## 8."):]
        self.assertIn("cudaGetDevice() failed", s8)
        self.assertIn("found version 12040", s8)
        self.assertIn("[AVISO] driver insuficiente; GAIN en CPU", s8)
        self.assertIn("torch==2.6.0+cu124", s8)
        self.assertIn("--extra-index-url https://pypi.org/simple", s8)
        self.assertIn("piloto obligatorio", s8)
        self.assertIn("> 8 h/rep", s8)

    def test_requerimientos_no_fijan_torch_y_documentan_la_opcion_cu124(self):
        lineas = [l.strip() for l in self.reqs.splitlines()
                  if l.strip() and not l.lstrip().startswith("#")]
        self.assertIn("torch", lineas)
        self.assertFalse(any(l.startswith("torch==") or "+cu" in l for l in lineas),
                         "torch no debe fijarse a un wheel +cuXXX en el fichero")
        for dato in ("550.163.01", "CUDA 12.4", "555.42.02", "+cu132", "580",
                     "torch==2.6.0+cu124", "https://download.pytorch.org/whl/cu124/",
                     "--extra-index-url https://pypi.org/simple",
                     "nvidia-cudnn-cu12==9.1.0.70", "ResolutionImpossible",
                     "pytorch-lightning", "pytorch-tabnet"):
            self.assertIn(dato, self.reqs)

    def test_presupuesto_reestima_con_piloto_y_mantiene_el_recorte(self):
        self.assertIn("asumen GPU", self.presupuesto)
        self.assertIn("modo driver 550", self.presupuesto.lower())
        self.assertIn("piloto", self.presupuesto.lower())
        self.assertIn("reestimar", self.presupuesto)
        self.assertIn("8 h/rep", self.presupuesto)
        self.assertIn("sigue vigente", self.presupuesto)

    def test_preload_antes_de_tf_sigue_intacta(self):
        src = leer(CLASES_SRC)
        self.assertLess(src.index("\nimport_torch_stack()\n"),
                        src.index("\n    import tensorflow as tf"))
        script_src = leer(SCRIPT_SRC)
        self.assertLess(script_src.index("from clases import"),
                        script_src.index("import tensorflow as tf"))
        self.assertLess(script_src.index("gpus = configure_tf_gpu()"),
                        script_src.index("set_memory_growth(g, True)"))


if __name__ == "__main__":
    unittest.main()
