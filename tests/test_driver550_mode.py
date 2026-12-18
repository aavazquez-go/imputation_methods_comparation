"""Modo driver 550 (CUDA 12.4): CPU explícito y automático, sin reinstalación.

Con driver 550.163.01, TF 2.21 (cu12.5, >= 555.42.02) y torch +cu132
(CUDA 13.2, >= 580) ven el dispositivo pero CUDA NO inicializa: ``gain``
revienta con ``cudaGetDevice() failed`` y los 3 métodos Torch con
``The NVIDIA driver on your system is too old (found version 12040)``.
Aquí se simulan ambos stacks (sin torch real, sin GPU, sin dataset) y se
comprueba la degradación, el aviso único, el respeto a `cpu`, la cobertura
de la guía/requerimientos/presupuesto y que la precarga previa a TF sigue.
La configuración de GPU de TF se decide de forma ESTÁTICA (build info +
nvidia-smi), sin ninguna op eager: cualquier `tf.zeros`/equivalente hace
fallar el TF simulado en los tests.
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


class _FakeTF:
    """TF simulado: cualquier op eager (`tf.zeros`, `tf.device`, ...) revienta.

    Registra TODAS las llamadas de configuración para poder exigir el orden
    `list_physical_devices` -> `get_build_info` -> `set_visible_devices` ->
    `set_memory_growth` y la ausencia de ops antes de configurar dispositivos.
    """

    def __init__(self, gpus=("GPU:0",), cuda_version="12.5.1", hide_exc=None):
        self.calls = []
        self._gpus = list(gpus)
        self._cuda_version = cuda_version
        self._hide_exc = hide_exc
        self.config = SimpleNamespace(
            list_physical_devices=self._list_physical_devices,
            set_visible_devices=self._set_visible_devices,
            experimental=SimpleNamespace(set_memory_growth=self._set_memory_growth),
        )
        self.sysconfig = SimpleNamespace(get_build_info=self._get_build_info)

    def _list_physical_devices(self, kind):
        self.calls.append(("list_physical_devices", kind))
        return list(self._gpus)

    def _set_visible_devices(self, devices, kind):
        self.calls.append(("set_visible_devices", devices, kind))
        if self._hide_exc is not None:
            raise self._hide_exc

    def _set_memory_growth(self, device, value):
        self.calls.append(("set_memory_growth", device, value))

    def _get_build_info(self):
        self.calls.append(("get_build_info",))
        return {"cuda_version": self._cuda_version}

    def __getattr__(self, name):
        def op_eager_prohibida(*args, **kwargs):
            self.calls.append(("op_eager", name))
            raise AssertionError(
                f"op eager de TF ejecutada antes de configurar dispositivos: {name}")
        return op_eager_prohibida


def smi(cuda="12.4", driver="550.163.01", stdout=None):
    """Cabecera de `nvidia-smi` simulada (CUDA Version / Driver Version)."""
    texto = stdout if stdout is not None else (
        f"| NVIDIA-SMI {driver}  Driver Version: {driver}  CUDA Version: {cuda} |\n")
    return SimpleNamespace(stdout=texto, stderr="", returncode=0)


def run_smi(*args, **kwargs):
    return MagicMock(return_value=smi(*args, **kwargs))


def configurar(falso, run=None):
    """`configure_tf_gpu` con `subprocess.run` simulado -> (gpus, salida)."""
    if run is None:
        run = run_smi()
    with patch("subprocess.run", run), \
            contextlib.redirect_stdout(io.StringIO()) as out:
        gpus = script.configure_tf_gpu(falso)
    return gpus, out.getvalue()


def importar_script_con_tf(falso, nombre, run=None):
    """Reejecuta el bloque TF de importación del script con tf y subprocess falsos."""
    if run is None:
        run = MagicMock(side_effect=FileNotFoundError("nvidia-smi"))
    spec = importlib.util.spec_from_file_location(nombre, SCRIPT_SRC)
    modulo = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"tensorflow": falso, nombre: modulo}), \
            patch("subprocess.run", run), \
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


class TfStaticConfig550Tests(unittest.TestCase):
    """Sin op eager: decisión estática y orden de la configuración de GPUs."""

    def sin_ops_eager(self, falso):
        self.assertNotIn("op_eager", [c[0] for c in falso.calls],
                         f"se ejecutó una op eager de TF: {falso.calls}")

    def orden_de_configuracion(self, falso):
        nombres = [c[0] for c in falso.calls]
        self.sin_ops_eager(falso)
        self.assertEqual(nombres[0], "list_physical_devices")
        self.assertIn("get_build_info", nombres)
        self.assertLess(nombres.index("list_physical_devices"),
                        nombres.index("get_build_info"))
        if "set_visible_devices" in nombres:
            self.assertLess(nombres.index("get_build_info"),
                            nombres.index("set_visible_devices"))
        if "set_memory_growth" in nombres:
            self.assertLess(nombres.index("get_build_info"),
                            nombres.index("set_memory_growth"))
            if "set_visible_devices" in nombres:
                self.assertLess(nombres.index("set_visible_devices"),
                                nombres.index("set_memory_growth"))

    def test_driver_insuficiente_oculta_gpu_sin_ops_eager(self):
        falso = _FakeTF()
        gpus, salida = configurar(falso, run_smi())
        self.assertEqual(gpus, [])
        self.assertEqual(falso.calls, [
            ("list_physical_devices", "GPU"),
            ("get_build_info",),
            ("set_visible_devices", [], "GPU"),
        ])
        self.orden_de_configuracion(falso)
        self.assertIn("[AVISO] driver insuficiente; GAIN en CPU", salida)
        self.assertIn("GPU ocultada", salida)
        self.assertNotIn("set_memory_growth", [c[0] for c in falso.calls])

    def test_driver_suficiente_no_oculta_la_gpu(self):
        falso = _FakeTF(gpus=("GPU:0", "GPU:1"))
        gpus, salida = configurar(falso, run_smi("12.8", "580.65.06"))
        self.assertEqual(gpus, ["GPU:0", "GPU:1"])
        self.assertNotIn("set_visible_devices", [c[0] for c in falso.calls])
        self.orden_de_configuracion(falso)
        self.assertNotIn("driver insuficiente", salida)

    def test_tabla_conocida_de_driver_por_version_cuda(self):
        # El header puede anunciar CUDA suficiente con un driver viejo:
        # CUDA 12.5 GA exige >= 555.42.02 y CUDA 13.x exige >= 580.
        for cuda_tf, cuda_smi, driver in (("12.5.1", "12.5", "550.163.01"),
                                         ("13.2.0", "13.2", "570.00.00")):
            with self.subTest(cuda_tf=cuda_tf):
                falso = _FakeTF(cuda_version=cuda_tf)
                gpus, salida = configurar(falso, run_smi(cuda_smi, driver))
                self.assertEqual(gpus, [])
                self.assertIn(("set_visible_devices", [], "GPU"), falso.calls)
                self.orden_de_configuracion(falso)
                self.assertIn("driver insuficiente", salida)

    def test_nvidia_smi_ausente_no_oculta(self):
        falso = _FakeTF()
        gpus, salida = configurar(
            falso, MagicMock(side_effect=FileNotFoundError("nvidia-smi")))
        self.assertEqual(gpus, ["GPU:0"])
        self.assertNotIn("set_visible_devices", [c[0] for c in falso.calls])
        self.orden_de_configuracion(falso)
        self.assertNotIn("driver insuficiente", salida)

    def test_version_no_parseable_no_oculta(self):
        falso = _FakeTF()
        gpus, salida = configurar(falso, run_smi(stdout="sin cabecera CUDA"))
        self.assertEqual(gpus, ["GPU:0"])
        self.assertNotIn("set_visible_devices", [c[0] for c in falso.calls])
        self.orden_de_configuracion(falso)
        self.assertNotIn("driver insuficiente", salida)

    def test_sin_gpu_visible_no_consulta_driver(self):
        falso = _FakeTF(gpus=())
        run = MagicMock()
        with patch("subprocess.run", run):
            self.assertEqual(script.configure_tf_gpu(falso), [])
        run.assert_not_called()
        self.assertEqual(falso.calls, [("list_physical_devices", "GPU")])
        self.sin_ops_eager(falso)

    def test_sin_ops_eager_y_orden_en_todos_los_escenarios(self):
        ocultado = RuntimeError(
            "Visible devices cannot be modified after being initialized")
        casos = (
            ("insuficiente", _FakeTF(), run_smi()),
            ("suficiente", _FakeTF(), run_smi("12.8", "580.65.06")),
            ("ocultado falla", _FakeTF(hide_exc=ocultado), run_smi()),
            ("sin nvidia-smi", _FakeTF(),
             MagicMock(side_effect=FileNotFoundError("nvidia-smi"))),
            ("sin CUDA en build", _FakeTF(cuda_version=""), run_smi()),
        )
        for etiqueta, falso, run in casos:
            with self.subTest(caso=etiqueta), \
                    patch("subprocess.run", run), \
                    contextlib.redirect_stdout(io.StringIO()):
                script.configure_tf_gpu(falso)
            self.orden_de_configuracion(falso)

    def test_bloque_de_importacion_driver_insuficiente(self):
        """Bloque real: oculta ANTES de set_memory_growth, sin ops eager."""
        falso = _FakeTF()
        modulo, salida = importar_script_con_tf(falso, "_driver550_r1_fallo", run_smi())
        self.assertEqual(modulo.gpus, [])
        self.assertEqual([c[0] for c in falso.calls], [
            "list_physical_devices", "get_build_info", "set_visible_devices"])
        self.orden_de_configuracion(falso)
        self.assertIn("[AVISO] driver insuficiente; GAIN en CPU", salida)
        self.assertIn("[AVISO] No hay GPU visible", salida)

    def test_bloque_de_importacion_driver_suficiente(self):
        """Con driver compatible: set_memory_growth funciona (no hay contexto eager)."""
        falso = _FakeTF()
        modulo, salida = importar_script_con_tf(
            falso, "_driver550_r1_ok", run_smi("12.8", "580.65.06"))
        self.assertEqual(modulo.gpus, ["GPU:0"])
        self.assertEqual([c[0] for c in falso.calls], [
            "list_physical_devices", "get_build_info", "set_memory_growth"])
        self.orden_de_configuracion(falso)
        self.assertIn(("set_memory_growth", "GPU:0", True), falso.calls)
        self.assertIn("[INFO]", salida)
        self.assertNotIn("[AVISO] driver insuficiente", salida)

    def test_bloque_de_importacion_sin_nvidia_smi(self):
        falso = _FakeTF()
        modulo, salida = importar_script_con_tf(falso, "_driver550_r1_sin_smi")
        self.assertEqual(modulo.gpus, ["GPU:0"])
        self.assertIn(("set_memory_growth", "GPU:0", True), falso.calls)
        self.orden_de_configuracion(falso)
        self.assertNotIn("driver insuficiente", salida)

    def test_bloque_de_importacion_ocultado_fallido_aviso_sin_garantia(self):
        """Sin ocultado no hay garantía de CPU: el aviso debe decirlo."""
        falso = _FakeTF(hide_exc=RuntimeError(
            "Visible devices cannot be modified after being initialized"))
        modulo, salida = importar_script_con_tf(
            falso, "_driver550_r1_ocultado_falla", run_smi())
        self.assertEqual(modulo.gpus, ["GPU:0"])
        self.assertEqual([c[0] for c in falso.calls], [
            "list_physical_devices", "get_build_info",
            "set_visible_devices", "set_memory_growth"])
        self.orden_de_configuracion(falso)  # ocultado ANTES de memory growth
        self.assertIn("GPU SIGUE VISIBLE", salida)
        self.assertIn("NO está garantizada", salida)
        self.assertNotIn("GAIN en CPU", salida)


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
