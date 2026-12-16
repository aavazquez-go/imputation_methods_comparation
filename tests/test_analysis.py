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
        """Holm no disminuye ningún p y preserva el orden de los p crudos."""
        by_repeat = paired_results({'a': 0.1, 'b': 0.2, 'c': 0.35, 'd': 0.8})
        raw = analysis.wilcoxon_pvalues(by_repeat)
        adjusted = analysis.holm_wilcoxon_family(by_repeat)
        self.assertEqual(set(raw), set(adjusted))
        self.assertEqual(len(raw), 6)  # 4 métodos => 6 pares
        for key, p in adjusted.items():
            self.assertGreaterEqual(p, raw[key] - 1e-12)
            self.assertLessEqual(p, 1.0)
            self.assertTrue(np.isfinite(p))
        ordered = sorted(raw, key=raw.get)
        self.assertEqual([adjusted[k] for k in ordered],
                         sorted(adjusted[k] for k in ordered))
        # La interfaz del plan es por par, y es simétrica.
        self.assertEqual(analysis.holm_wilcoxon(by_repeat, 'a', 'b'),
                         adjusted[('a', 'b')])
        self.assertEqual(analysis.holm_wilcoxon(by_repeat, 'b', 'a'),
                         adjusted[('a', 'b')])
        self.assertTrue(np.isnan(analysis.holm_wilcoxon(by_repeat, 'a', 'zzz')))


class EnergyTests(unittest.TestCase):
    def test_energy_returns_two_floats(self):
        """Siempre dos floats: degradación sin codecarbon y medida real en destino."""
        # Forzamos la ausencia de codecarbon para que el test valga también en
        # la máquina destino (aquí no está instalado, por restricción del plan).
        with patch.dict(sys.modules, {'codecarbon': None}), \
                contextlib.redirect_stdout(io.StringIO()) as buf:
            runtime_s, energy_kwh = analysis.measure_energy(lambda: None)
        self.assertIsInstance(runtime_s, float)
        self.assertIsInstance(energy_kwh, float)
        self.assertGreaterEqual(runtime_s, 0.0)
        self.assertTrue(np.isnan(energy_kwh), 'sin medidor: NaN, nunca 0 silencioso')
        self.assertIn('[DEGRADACIÓN]', buf.getvalue())
        self.assertIn('codecarbon', buf.getvalue())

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
