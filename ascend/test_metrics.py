"""Offline unit tests for the end-to-end Qwen3 training metrics."""

import json
import unittest

from ascend.metrics import summarize


QWEN = dict(model='Qwen3', layers=28, hidden_size=2048, intermediate_size=6144,
            heads=16, kv_heads=8, head_dim=128, vocab_size=151936, tied=True,
            batch=2, seq=2048, world_size=2, steps=12, warmup=2, dtype='bf16', seed=7123)
PARAMS = 1_720_574_976
DEVICE = 'Ascend950DT_9582'


def window(ms=250, peak_gib=39):
    return dict(steady_ms=ms, e2e_ms=ms + 20, peak_gib=peak_gib, step_ms=[ms] * 10)


class TrainingMetricsTest(unittest.TestCase):
    def test_dense_gqa_accounting(self):
        out = summarize(QWEN, [window()], PARAMS, DEVICE, 32)
        self.assertEqual(out['linear_flops_per_token'], 10_322_706_432)
        self.assertEqual(out['attention_flops_per_token'], 704_987_136)
        self.assertEqual(out['global_tokens'], 8192)
        self.assertEqual(out['tokens_s'], 32_768)
        self.assertEqual(out['tokens_s_per_device'], 16_384)
        self.assertEqual(out['peak_tflops_per_device'], 432)
        global_flops = 11_027_693_568 * 8192
        self.assertEqual(out['flops_per_step'], global_flops)
        self.assertAlmostEqual(out['achieved_tflops_per_device'], global_flops / .25 / 2e12)
        self.assertAlmostEqual(out['mfu_pct'], 100 * global_flops / .25 / 864e12)
        json.dumps(out, allow_nan=False)

    def test_parameters_and_work_are_distinct(self):
        tied = summarize(QWEN, [window()], PARAMS, DEVICE, 32)
        untied = summarize(dict(QWEN, tied=False), [window()], PARAMS + 311_164_928, DEVICE, 32)
        self.assertEqual(untied, tied)
        with self.assertRaisesRegex(ValueError, 'parameter count'):
            summarize(dict(QWEN, tied=False), [window()], PARAMS, DEVICE, 32)
        with self.assertRaisesRegex(ValueError, 'parameter count'):
            summarize(QWEN, [window()], PARAMS - 28 * 2 * 128, DEVICE, 32)

    def test_causal_cost_from_small_explicit_matrices(self):
        # Use a query width different from the hidden size.
        work = dict(QWEN, layers=1, hidden_size=12, intermediate_size=16,
                    heads=4, kv_heads=2, head_dim=4, seq=7, vocab_size=32)
        matrices = [(12, 16), (12, 8), (12, 8), (16, 12),
                    (12, 16), (12, 16), (16, 12), (12, 32)]
        weights = sum(a*b for a, b in matrices)
        out = summarize(work, [window()], weights + 3*12 + 2*4, DEVICE, 32)
        pairs = sum(i + 1 for i in range(7))
        forward = 7 * 2 * weights + 2 * 2 * 4 * 4 * pairs
        self.assertEqual(out['flops_per_token'] * 7, 3 * forward)

    def test_percentiles_use_individual_steps(self):
        a, b = window(245.5), window(255.5, 41)
        a['step_ms'] = list(range(241, 251))
        b['step_ms'] = list(range(251, 261))
        out = summarize(QWEN, [b, a], PARAMS, DEVICE, 32)
        self.assertEqual(out['step_ms'], 250.5)
        self.assertEqual(out['p50_ms'], 250)
        self.assertEqual(out['p95_ms'], 259)
        self.assertEqual(out['step_samples'], 20)
        self.assertEqual(out['peak_gib'], 41)
        more = summarize(QWEN, [b, a, window(990)], PARAMS, DEVICE, 32)
        self.assertEqual(more['step_ms'], 255.5)
        self.assertAlmostEqual(more['mfu_pct'] * 255.5, out['mfu_pct'] * 250.5)

    def test_legacy_windows_do_not_imply_step_percentiles(self):
        old = dict(model='Qwen3', layers=8, hidden_size=512, intermediate_size=1536,
                   vocab_size=8192, heads=8, kv_heads=4, seq=512, batch=2,
                   world_size=2, steps=20, warmup=5, seed=7123, dtype='bf16')
        times = [dict(steady_ms=90, e2e_ms=95, peak_gib=.74)]
        out = summarize(old, times, 33_564_160, DEVICE, 32)
        self.assertEqual(out['global_tokens'], 2048)
        self.assertIsNone(out['p50_ms'])
        self.assertIsNone(out['p95_ms'])
        self.assertEqual(out['step_samples'], 0)

    def test_reject_invalid_measurements_and_hardware(self):
        for device, cores in ((DEVICE, 36), ('unknown', 32), (DEVICE, None)):
            with self.subTest(device=device, cores=cores), self.assertRaises(ValueError):
                summarize(QWEN, [window()], PARAMS, device, cores)
        for changes in (dict(warmup=12), dict(dtype='fp32'), dict(tied='true'),
                        dict(kv_heads=3), dict(batch=0), dict(world_size=1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                summarize(dict(QWEN, **changes), [window()], PARAMS, DEVICE, 32)
        for times in ([], [window(0)], [window(float('nan'))],
                      [dict(window(), step_ms=[1] * 9)],
                      [dict(window(), step_ms=[float('inf')] * 10)],
                      [window(), dict(steady_ms=80, e2e_ms=90, peak_gib=1)]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                summarize(QWEN, times, PARAMS, DEVICE, 32)


if __name__ == '__main__':
    unittest.main()
