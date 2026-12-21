"""Regression tests for screening, confirmation and replay. No accelerator required."""
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ascend import perf
from ascend.task import LARGE, LARGE_BASE, validate_large
from evolve import read

OPT = dict(forward=1, backward=0, keep=True, optimizer='local')


def fake_run(recipe, ms, p95=None, seed=7123):
    return dict(
        seed=seed, recipe=recipe, rows=[],
        info=dict(nparams=1_720_574_976, device='Ascend950DT_9582', cube_cores=32),
        times=[dict(steady_ms=ms, e2e_ms=ms, step_ms=[ms]*7 + [p95 or ms],
                    peak_gib=35.) for _ in range(3)])


class PerformanceTest(unittest.TestCase):
    def test_throughput_is_scored_once(self):
        a, b = fake_run(LARGE_BASE, 500), fake_run(OPT, 400)
        r = perf.confirm(a, b, b, a, 1.11, 1.02)
        self.assertTrue(r['passed'])
        self.assertAlmostEqual(r['combined']['score'], 1.25)
        self.assertEqual(r['combined']['step_ms'], -100.)
        self.assertAlmostEqual(r['candidate']['mfu_pct']/r['baseline']['mfu_pct'], 1.25)
        self.assertEqual(r['candidate']['step_samples'], 48)

    def test_tail_latency_and_both_orders(self):
        a = fake_run(LARGE_BASE, 500)
        b = fake_run(OPT, 400)
        slow = fake_run(OPT, 400, p95=530)
        self.assertFalse(perf.confirm(a, slow, slow, a, 1.1, 1.02)['passed'])
        self.assertFalse(perf.confirm(a, b, b, fake_run(LARGE_BASE, 390), 1.1, 1.02)['passed'])
        self.assertFalse(perf.confirm(a, b, b, a, 1.01, 1.02)['passed'])
        self.assertFalse(perf.confirm(a, b, b, a, 1.5, 1.26)['passed'])

    def test_pool_rejects_incompatible_records(self):
        a = fake_run(LARGE_BASE, 500)
        for other in (fake_run(OPT, 400), dict(a, seed=0), dict(a, info={})):
            with self.assertRaises(ValueError):
                perf.pooled(a, other)
        self.assertAlmostEqual(perf.noise_threshold(a, a), 1.02)
        self.assertAlmostEqual(perf.noise_threshold(a, fake_run(LARGE_BASE, 400)), 1.5)

    def test_reject_unbounded_recipe(self):
        for recipe in [dict(OPT, keep=1), dict(OPT, code='x'), dict(OPT, backward=1),
                       dict(OPT, forward=-1), dict(OPT, optimizer='fast')]:
            with self.assertRaises(ValueError):
                validate_large(recipe)

    @patch.object(perf, 'fingerprints', return_value={})
    @patch.object(perf, 'ask')
    @patch.object(perf, 'launch')
    def test_failed_trial_does_not_win(self, launch, ask, fingerprint):
        bad = dict(OPT, optimizer='foreach')
        ask.side_effect = [dict(recipe=bad, parent='base'), dict(recipe=OPT, parent='base')]

        def measure(folder, name, recipe, seed, ref, save, resume, cache):
            if recipe == bad:
                raise ValueError('final hash mismatch')
            return fake_run(recipe, 500 if recipe == LARGE_BASE else 400, seed=seed)

        launch.side_effect = measure
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            result = perf.run(Path(d), 2, secret='', cache=Path(d))
            self.assertEqual(read(Path(d)/'campaign.json'), result)
        self.assertEqual(result['accepted'], 'trial2')
        self.assertEqual(result['history'][1]['feedback'], 'numeric_failure')
        self.assertIsNone(result['history'][1]['score'])
        self.assertEqual([c.args[1] for c in launch.call_args_list][-5:],
                         ['confirm_a1', 'confirm_b1', 'confirm_b2', 'confirm_a2', 'confirm_restart'])

    def test_gateway_secret_removed_on_exception(self):
        def fail(history, work):
            self.assertEqual(os.environ.get('OPENMLE_LLM_API_KEY'), 'example')
            raise RuntimeError('failed')

        with patch.dict(os.environ):
            with self.assertRaises(RuntimeError):
                perf.ask([], LARGE, 'example', fail)
            self.assertNotIn('OPENMLE_LLM_API_KEY', os.environ)
