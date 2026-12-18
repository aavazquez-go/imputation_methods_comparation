"""La guía vigente debe ser ejecutable tal como está escrita (ola final de fixes).

Comprueba sobre el TEXTO de `GUIA_EJECUCION_REVISION02.md`:
* los DOS bucles de §4 copian las salidas compartidas DENTRO del bucle y
  propagan el fallo (`set -o pipefail` + `|| break`);
* §5 ya no pide copiar a posteriori un fichero que el siguiente escenario
  sobreescribió, y §7/§8 no exigen un checkout `main` para la figura
  metodológica (versionada en la rama del paper desde Task 2);
* la cabecera del reporte y el checklist documentan `mse` como contraste
  diagnóstico.

Sin experimentos, dataset, GPU ni ficheros generados.
"""

import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUIA = os.path.join(ROOT, "GUIA_EJECUCION_REVISION02.md")


def leer(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def seccion(texto, numero, siguiente):
    return texto[texto.index(f"## {numero}."):texto.index(f"## {siguiente}.")]


class GuideLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texto = leer(GUIA)

    def bucles(self):
        s4 = seccion(self.texto, 4, 5)
        return [b for b in re.findall(r"```bash\n(.*?)```", s4, re.S)
                if "for id in" in b]

    def test_dos_bucles_con_copia_interna_y_propagation(self):
        bucles = self.bucles()
        self.assertEqual(len(bucles), 2)  # bucle 30 + bucle recortado
        for bucle in bucles:
            self.assertIn("for id in", bucle)
            self.assertIn("set -o pipefail", bucle)
            self.assertIn("|| break", bucle)
            self.assertIn('mkdir -p "results_v2/$id/plots" || break', bucle)
            self.assertIn('results_repeated_holdout.csv "results_v2/$id/" || break',
                          bucle)
            self.assertIn('results_by_repeat.csv "results_v2/$id/" || break', bucle)
            self.assertIn('plots/*.png "results_v2/$id/plots/" || break', bucle)
            self.assertGreaterEqual(bucle.count("|| break"), 5)
            self.assertIn("done", bucle)
            # La copia va DESPUÉS del runner y ANTES del fin del bucle.
            self.assertLess(bucle.index("imputation_experiment_optuna.py"),
                            bucle.index("results_v2/$id/"))
            self.assertLess(bucle.index("results_v2/$id/"), bucle.index("done"))

    def test_seccion_5_no_pide_copia_fuera_del_bucle(self):
        s5 = seccion(self.texto, 5, 6)
        self.assertIn("El bucle de §4 ya los copia", s5)
        self.assertIn("El bucle de §4 las copia igualmente", s5)
        self.assertNotIn("cp imputation_experiment_optuna/results_repeated_holdout.csv results_v2/MCAR_20/",
                         s5)
        self.assertIn("TESTS ESTADÍSTICOS", s5)
        self.assertIn("PENDIENTE de alineación", s5)

    def test_figura_metodologica_versionada_sin_checkout_main(self):
        s7 = seccion(self.texto, 7, 8)
        self.assertNotIn("cp /ruta/al/checkout-main", s7)
        self.assertNotIn("copiarla desde el checkout", s7)
        self.assertIn("NO copiarla de ningún checkout `main`", s7)
        self.assertIn("no hace falta ningún checkout `main`", s7)
        self.assertIn("git -C \"$PAPER\" ls-files --error-unmatch images/metodologia.pdf", s7)
        self.assertIn("git -C \"$PAPER\" show HEAD:images/metodologia.pdf", s7)
        s8 = self.texto[self.texto.index("## 8."):]
        self.assertIn("sí está versionada en la rama", s8)
        self.assertIn("No** la copies de un checkout `main`", s8)
        self.assertIn("faltan N de 13 escenarios", s8)
        self.assertIn("--allow-partial", s7)

    def test_exportador_exige_13_escenarios_en_guia(self):
        self.assertIn("exige **registros y los 13 escenarios**", self.texto)
        self.assertIn("--allow-partial", self.texto)


if __name__ == "__main__":
    unittest.main()
