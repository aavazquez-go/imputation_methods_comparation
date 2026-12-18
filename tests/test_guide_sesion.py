"""Guía §9: sesión persistente y reconexión SSH sin tmux/sudo.

Comprueba sobre el TEXTO de `GUIA_EJECUCION_REVISION02.md` que la sección 9
documenta nohup/setsid, los PID, el script de la matriz (13 escenarios con
copias dentro del bucle y propagación de fallos), la reconexión con `pgrep`,
el resumen de checkpoints y la reanudación con `--resume` y el mismo
`--n-repeats`; sin exigir `tmux` ni `sudo` en la máquina destino.

Sin experimentos, dataset, GPU ni ficheros generados.
"""

import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUIA = os.path.join(ROOT, "GUIA_EJECUCION_REVISION02.md")

ESCENARIOS = (
    "MCAR_20 MCAR_30 MCAR_40 MCAR_50 MAR_20 MAR_30 MAR_40 MAR_50 "
    "MNAR_20 MNAR_30 MNAR_40 MNAR_50 SME_20"
).split()


def leer(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class GuideSesionPersistenteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texto = leer(GUIA)
        cls.s9 = cls.texto[cls.texto.index("## 9."):]
        cls.bloques = re.findall(r"```bash\n(.*?)```", cls.s9, re.S)

    def test_seccion_9_existe_y_no_exige_tmux_ni_sudo(self):
        self.assertIn("## 9. Sesión persistente y reconexión SSH (sin tmux)",
                      self.texto)
        # tmux/screen son opcionales, no requisito de la máquina destino.
        self.assertIn("opcional", self.s9)
        self.assertIn("Si existieran", self.s9)
        self.assertIn("nohup` y `setsid` son de coreutils", self.s9)
        # Ningún comando de §9 invoca sudo ni instala paquetes.
        self.assertNotRegex(self.s9, r"(?m)^\s*sudo\b")
        self.assertNotRegex(self.s9, r"(?m)^\s*(apt|apt-get|yum|dnf)\b")
        # Sin rutas personales hardcodeadas: misma convención que §4.
        self.assertNotIn("~/Workspace", self.s9)
        self.assertNotRegex(self.s9, r"~/[^\s`]+")
        self.assertEqual(
            self.s9.count("cd /ruta/a/imputation_methods_comparation"), 2)
        for bloque in self.bloques:
            if "experiment.pid" in bloque and "--pilot" in bloque:
                self.assertIn("cd /ruta/a/imputation_methods_comparation", bloque)
            if "pgrep -af imputation_experiment_optuna" in bloque:
                self.assertIn("cd /ruta/a/imputation_methods_comparation", bloque)

    def test_utilidades_y_lanzamiento_desatendido(self):
        self.assertIn("command -v tmux screen nohup setsid", self.s9)
        for token in ("nohup", "setsid", "-u", "experiment.pid",
                      "imputation_experiment_optuna.py", "--pilot",
                      "--n-repeats 5", "--resume", "experiment.log",
                      "SIGHUP", "disown"):
            self.assertIn(token, self.s9, f"falta {token!r} en §9")
        # El lanzamiento del piloto va en segundo plano con nohup y -u.
        lanzamiento = "\n".join(
            b for b in self.bloques
            if "experiment.pid" in b and "--pilot" in b)
        self.assertIn("nohup .venv/bin/python -u imputation_experiment_optuna.py",
                      lanzamiento)
        self.assertIn("2>&1 &", lanzamiento)

    def test_matriz_13_escenarios_con_copias_dentro_del_bucle(self):
        self.assertIn("run_matrix.sh", self.s9)
        self.assertIn("echo $! > matrix.pid", self.s9)
        self.assertIn("nohup bash run_matrix.sh", self.s9)
        self.assertIn("chmod +x run_matrix.sh", self.s9)
        scripts = [b for b in self.bloques if "for id in" in b]
        self.assertEqual(len(scripts), 1)
        script = scripts[0]
        normalizado = " ".join(script.replace("\\\n", " ").split())
        self.assertIn("set -o pipefail", script)
        self.assertIn("for id in " + " ".join(ESCENARIOS) + "; do", normalizado)
        for escenario in ESCENARIOS:
            self.assertIn(escenario, script)
        self.assertIn('echo "=== $id $(date -Is) ===" >> experiment.log || break',
                      script)
        self.assertIn('--scenario "$id" --n-repeats 30 --resume >> experiment.log 2>&1 || break',
                      script)
        self.assertIn("results_repeated_holdout.csv", script)
        self.assertIn("results_by_repeat.csv", script)
        self.assertIn("plots/*.png", script)
        self.assertIn("=== FIN $(date -Is) ===", script)
        self.assertGreaterEqual(script.count("|| break"), 6)
        self.assertIn("done", script)
        # Las copias van DENTRO del bucle, después del runner y antes de done.
        self.assertLess(script.index("imputation_experiment_optuna.py"),
                        script.index("results_v2/$id/"))
        self.assertLess(script.index("results_v2/$id/"), script.index("done"))

    def test_reconexion_ssh_y_resumen_de_checkpoints(self):
        for token in (
            "pgrep -af imputation_experiment_optuna",
            "ps -p \"$(cat matrix.pid 2>/dev/null)\" -o pid,etime,cmd",
            "cat .experiment.lock 2>/dev/null",
            "grep '^=== ' experiment.log | tail -3",
            "tail -n 20 experiment.log",
            "checkpoint_repetitions.jsonl",
            "n_repeats",
            "finished_at",
            "rep",
            "meta",
        ):
            self.assertIn(token, self.s9, f"falta {token!r} en §9")
        reconexion = "\n".join(
            b for b in self.bloques
            if "pgrep -af imputation_experiment_optuna" in b)
        self.assertIn("cat matrix.pid", reconexion)
        self.assertIn(".experiment.lock", reconexion)
        resumen = "\n".join(
            b for b in self.bloques
            if "checkpoint_repetitions.jsonl" in b)
        self.assertIn("results_v2", resumen)
        self.assertIn("json.loads", resumen)

    def test_reanudacion_mismo_escenario_y_mismo_n_repeats(self):
        self.assertIn("Reanudar tras un corte", self.s9)
        self.assertIn("MISMO escenario con el MISMO `--n-repeats` y `--resume`",
                      self.s9)
        self.assertIn("No lances dos ejecuciones a la vez", self.s9)
        self.assertIn("rm .experiment.lock", self.s9)

    def test_enlaces_en_secciones_previas(self):
        s1 = self.texto[self.texto.index("## 1."):self.texto.index("## 2.")]
        self.assertIn("`tmux` es **opcional**", s1)
        self.assertIn("nohup`/`setsid`", s1)
        self.assertIn("sección 9", s1)
        s3 = self.texto[self.texto.index("## 3."):self.texto.index("## 4.")]
        self.assertIn("sección 9", s3)
        s4 = self.texto[self.texto.index("## 4."):self.texto.index("## 5.")]
        self.assertIn("sección 9", s4)
        s8 = self.texto[self.texto.index("## 8."):self.texto.index("## 9.")]
        self.assertIn("Session closed", s8)
        self.assertIn("sección 9", s8)


if __name__ == "__main__":
    unittest.main()
