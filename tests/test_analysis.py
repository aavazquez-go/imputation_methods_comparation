"""Tests estadísticos y eficiencia energética de la revisión 02 (Task 9).

Todo sintético: muestras pareadas por repetición sobre el esquema de
``RESULT_METRICS`` y un ``fn`` trivial para la energía. Sin dataset real,
GPU ni experimentos; la medición real con codecarbon se activa en destino.
"""

import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import analysis
from experiment_config import RESULT_METRICS


def paired_results(levels, n=8, seed=0):
    """``by_repeat`` sintético con todas las métricas del esquema activo."""
    rng = np.random.default_rng(seed)
    return {
        method: [dict.fromkeys(RESULT_METRICS, np.nan) | {
            'mse': float(level + rng.normal(0, 0.02 * (1 + i))),
            'fit_time': 0.01 * (1 + i),
            'impute_time': 0.02 * (1 + i),
        } for _ in range(n)]
        for i, (method, level) in enumerate(levels.items())
    }


def holm_paired_results():
    """4 métodos × 10 repeticiones pareadas: dos clusters, ruido y empates de p.

    Wilcoxon exacto de n=10 (sin ceros ni empates en |diferencias|) da p crudos
    DESIGUALES con empates: 0.001953125, 0.00390625 y 0.845703125. Es decir,
    Holm no degenera en Bonferroni: hay meseta step-down y recorte a 1.0.
    """
    j = np.arange(1, 11)
    noise = 0.002 * np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1]) * j
    a = 0.1 + 0.001 * j
    c = a + 1.0
    c[9] = a[9] - 0.001  # una diferencia negativa de rango pequeño
    levels = {'a': a, 'b': a + noise, 'c': c, 'd': c + noise}
    return {
        method: [dict.fromkeys(RESULT_METRICS, np.nan) | {'mse': float(v)}
                 for v in values]
        for method, values in levels.items()
    }


class StatisticalTests(unittest.TestCase):
    def test_friedman_requires_multiple_methods(self):
        """Friedman/Nemenyi exige >= 3 métodos y repeticiones pareadas."""
        single = analysis.friedman_nemenyi(paired_results({'a': 0.1}))
        self.assertFalse(single['available'])
        self.assertIn('3 métodos', single['reason'])
        self.assertEqual(single['nemenyi'], {})

        two = analysis.friedman_nemenyi(paired_results({'a': 0.1, 'b': 0.2}))
        self.assertFalse(two['available'])

        three = analysis.friedman_nemenyi(
            paired_results({'a': 0.1, 'b': 0.2, 'c': 0.3}, n=6))
        self.assertTrue(three['available'])
        self.assertEqual(three['metric'], 'mse')
        self.assertEqual(three['n_repeats'], 6)
        self.assertEqual(len(three['nemenyi']), 3)  # k(k-1)/2 pares
        self.assertTrue(np.isfinite(three['friedman_statistic']))
        self.assertGreaterEqual(three['friedman_pvalue'], 0.0)
        self.assertLessEqual(three['friedman_pvalue'], 1.0)
        self.assertGreater(three['critical_difference'], 0.0)
        for p in three['nemenyi'].values():
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

        # NaN = métrica no medible (SME_20): descarta la repetición incompleta,
        # nunca la rellena con 0 ni desalinea las muestras pareadas.
        with_nan = paired_results({'a': 0.1, 'b': 0.2, 'c': 0.3}, n=6)
        with_nan['c'][3]['mse'] = np.nan
        degraded = analysis.friedman_nemenyi(with_nan)
        self.assertEqual(degraded['n_repeats'], 5)

    def test_holm_correction_monotone(self):
        """Holm step-down real: p desiguales, meseta, recorte a 1.0 y valores exactos."""
        # (1) Unidad de la corrección con p crudos controlados y DESIGUALES.
        #     Potencias de 2 para comparar exacto, sin depender de la versión de
        #     scipy: se parchea sólo el proveedor de p (wilcoxon_pvalues), nunca
        #     la corrección bajo prueba. m=6 => multiplicadores 6,5,4,3,2,1.
        raw_p = {
            ('a', 'b'): 0.0078125, ('a', 'c'): 0.015625,
            ('a', 'd'): 0.03125, ('b', 'c'): 0.25,
            ('b', 'd'): 0.625, ('c', 'd'): 0.75,
        }
        with patch('analysis.wilcoxon_pvalues', return_value=raw_p):
            adjusted_p = analysis.holm_wilcoxon_family({})
            self.assertEqual(adjusted_p, {
                ('a', 'b'): 0.046875, ('a', 'c'): 0.078125,
                ('a', 'd'): 0.125, ('b', 'c'): 0.75,
                ('b', 'd'): 1.0, ('c', 'd'): 1.0,
            })
            # Recorte: 2·0.625 = 1.25 > 1 ⇒ 1.0 (sin min() daría 1.25).
            self.assertGreater(2 * raw_p[('b', 'd')], 1.0)
            self.assertEqual(adjusted_p[('b', 'd')], 1.0)
            # Step-down: 1·0.75 = 0.75 < máximo acumulado; sin el max() en
            # analysis.py ese par quedaría en 0.75 en vez de 1.0.
            self.assertEqual(adjusted_p[('c', 'd')], 1.0)
            self.assertGreater(adjusted_p[('c', 'd')], raw_p[('c', 'd')])
            self.assertEqual(analysis.holm_wilcoxon({}, 'd', 'c'), 1.0)

        # (2) Comportamiento real: Wilcoxon sobre 'by_repeat' => p desiguales
        #     con empates (no el caso degenerado de p idénticos = Bonferroni).
        by_repeat = holm_paired_results()
        raw = analysis.wilcoxon_pvalues(by_repeat)
        adjusted = analysis.holm_wilcoxon_family(by_repeat)
        self.assertEqual(set(raw), set(adjusted))
        self.assertEqual(len(raw), 6)  # 4 métodos => 6 pares
        self.assertEqual(raw, {
            ('a', 'b'): 0.845703125, ('a', 'c'): 0.00390625,
            ('a', 'd'): 0.00390625, ('b', 'c'): 0.001953125,
            ('b', 'd'): 0.00390625, ('c', 'd'): 0.845703125,
        })
        self.assertEqual(len(set(raw.values())), 3, 'p crudos desiguales y con empates')
        self.assertEqual(adjusted, {
            ('a', 'b'): 1.0, ('a', 'c'): 0.01953125,
            ('a', 'd'): 0.01953125, ('b', 'c'): 0.01171875,
            ('b', 'd'): 0.01953125, ('c', 'd'): 1.0,
        })
        for key, p in adjusted.items():
            self.assertGreaterEqual(p, raw[key])
            self.assertLessEqual(p, 1.0)
            self.assertTrue(np.isfinite(p))
        ordered = sorted(raw, key=raw.get)
        self.assertEqual([adjusted[k] for k in ordered],
                         sorted(adjusted[k] for k in ordered))
        # Meseta step-down: sin el máximo acumulado ('a','d') valdría
        # 4·0.00390625 = 0.015625; el max() lo sube a 0.01953125.
        self.assertGreater(adjusted[('a', 'd')], 4 * raw[('a', 'd')])
        # Recorte: 2·0.845703125 = 1.69140625 > 1 ⇒ 1.0.
        self.assertGreater(2 * raw[('a', 'b')], 1.0)
        self.assertEqual(adjusted[('a', 'b')], 1.0)
        # La interfaz del plan es por par, y es simétrica.
        self.assertEqual(analysis.holm_wilcoxon(by_repeat, 'a', 'd'),
                         adjusted[('a', 'd')])
        self.assertEqual(analysis.holm_wilcoxon(by_repeat, 'd', 'a'),
                         adjusted[('a', 'd')])
        self.assertTrue(np.isnan(analysis.holm_wilcoxon(by_repeat, 'a', 'zzz')))


class EnergyTests(unittest.TestCase):
    def test_energy_returns_two_floats(self):
        """Siempre dos floats: degradación sin codecarbon y medida real en destino."""
        # Forzamos la ausencia de codecarbon para que el test valga también en
        # la máquina destino (aquí no está instalado, por restricción del plan).
        with patch('analysis._ENERGY_WARNED', False), \
                patch.dict(sys.modules, {'codecarbon': None}), \
                contextlib.redirect_stdout(io.StringIO()) as buf:
            runtime_s, energy_kwh = analysis.measure_energy(lambda: None)
            # Task 10: un solo aviso aunque se mida por (método, repetición).
            analysis.measure_energy(lambda: None)
        self.assertIsInstance(runtime_s, float)
        self.assertIsInstance(energy_kwh, float)
        self.assertGreaterEqual(runtime_s, 0.0)
        self.assertTrue(np.isnan(energy_kwh), 'sin medidor: NaN, nunca 0 silencioso')
        self.assertIn('[DEGRADACIÓN]', buf.getvalue())
        self.assertIn('codecarbon', buf.getvalue())
        self.assertEqual(buf.getvalue().count('[DEGRADACIÓN]'), 1)

        # Camino real (OfflineEmissionsTracker) simulado sin instalar paquetes:
        # se extrae energy_consumed de los datos devueltos por stop().
        class FakeTracker:
            final_emissions_data = None

            def start(self):
                self.started = True

            def stop(self):
                return SimpleNamespace(energy_consumed=0.00042)

        with patch('analysis._energy_tracker', return_value=FakeTracker()):
            runtime_s, energy_kwh = analysis.measure_energy(lambda: sum(range(100)))
        self.assertIsInstance(runtime_s, float)
        self.assertIsInstance(energy_kwh, float)
        self.assertAlmostEqual(energy_kwh, 0.00042)


if __name__ == '__main__':
    unittest.main()
