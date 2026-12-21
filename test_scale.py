"""4B search and workload tests, independent of the NPU runtime."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ascend import large_propose, perf, report
from ascend.evaluate import evaluate
from ascend.metrics import summarize
from ascend.task import LARGE_BASE, FOUR, INCUMBENT
from ascend.test_checks import audit
from ascend.test_perf import fake_run
from evolve import read, write


PACKED = dict(INCUMBENT, optimizer='packed')
N = 4_022_468_096


class ScaleTests(unittest.TestCase):
    def test_four_gqa(self):
        row = fake_run(LARGE_BASE, 500)
        row['info']['nparams'] = N
        metrics = perf.pooled(row)
        self.assertEqual(metrics['global_tokens'], 8192)
        self.assertEqual(metrics['linear_flops_per_token'], 24_133_632_000)
        self.assertEqual(metrics['attention_flops_per_token'], 1_812_824_064)
        self.assertEqual(metrics['flops_per_step'], 212_553_368_076_288)
        self.assertAlmostEqual(metrics['mfu_pct'], 100 * 212_553_368_076_288 / 0.5 / 864e12)
        self.assertEqual(metrics['tokens_s'], 16_384)
        with self.assertRaisesRegex(ValueError, 'parameter count'):
            summarize(FOUR, row['times'], 1_720_574_976, 'Ascend950DT_9582', 32)

    def test_correct_model_required(self):
        rows = audit()
        for row in rows:
            row['tokens'] = 4096
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(2):
                write(Path(tmp)/f'rank{i}.json', dict(
                    rank=i, recipe=LARGE_BASE, work=FOUR, nparams=N, shard_size=N//2,
                    torch='test', device='Ascend950DT_9582', cube_cores=32, memory_bytes=96*2**30,
                    audit_state_sha256=str(i)*64, final_state_sha256=str(i)*64, resume_step=0,
                    audit=[r for r in rows if r['rank'] == i], times=[dict(
                        steady_ms=500, e2e_ms=501, peak_gib=65, step_ms=[500]*8, loss=12, norm=4)]))
            ok = evaluate(Path(tmp), LARGE_BASE, FOUR['seed'], 1, large=True, four=True)
            self.assertEqual(ok['metrics']['tokens_s'], 16_384)
            with self.assertRaisesRegex(ValueError, 'workload'):
                evaluate(Path(tmp), LARGE_BASE, FOUR['seed'], 1, large=True)

    @patch.object(large_propose.evo, '_chat')
    def test_feedback_and_exclusions(self, chat):
        history = [dict(id='base', parent=None, recipe=LARGE_BASE, score=1., feedback='passed'),
                   dict(id='trial1', parent='base', recipe=INCUMBENT, score=1.42,
                        feedback='passed', metrics=dict(peak_gib=65, tokens_s=12_000))]
        chat.return_value = (json.dumps(dict(recipe=PACKED, hypothesis='向量合并')), {})
        out = large_propose.propose(history, FOUR)
        self.assertEqual(out['recipe'], PACKED)
        messages = chat.call_args.args[0]
        payload = json.loads(messages[1]['content'])
        self.assertEqual(payload['workload'], FOUR)
        self.assertEqual(len(payload['untried']), 16)
        self.assertNotIn(INCUMBENT, payload['untried'])
        self.assertNotIn('foreach', {r['optimizer'] for r in payload['untried']})
        self.assertEqual(payload['history'][1]['metrics']['tokens_s'], 12000)
        chat.return_value = (json.dumps(dict(recipe=dict(PACKED, optimizer='foreach'),
                                             hypothesis='不应入选')), {})
        with self.assertRaisesRegex(RuntimeError, 'No valid untested'):
            large_propose.propose(history, FOUR)

    @patch.object(perf, 'ask', return_value=dict(recipe=PACKED, parent='trial1'))
    @patch.object(perf, 'launch')
    def test_transfer_before_proposal_and_fallback(self, launch, ask):
        def measure(folder, name, recipe, seed, ref, save, resume, *, cache, four):
            self.assertTrue(four)
            if recipe == PACKED:
                raise ValueError('state hash mismatch')
            result = fake_run(recipe, 700 if recipe == LARGE_BASE else 520, seed=seed)
            result['info']['nparams'] = N
            return result
        launch.side_effect = measure
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            state = perf.run(Path(tmp), 1, four=True)
            self.assertEqual(read(Path(tmp)/'campaign.json'), state)
            self.assertIn('Qwen3-4B', report.render(Path(tmp)))
        self.assertEqual(state['accepted'], 'trial1')
        self.assertEqual(state['trials'][0]['proposal']['operation'], 'Transfer')
        self.assertEqual(state['trials'][1]['failure'], 'numeric_failure')
        self.assertEqual(ask.call_count, 1)
        self.assertEqual(ask.call_args.args[1], FOUR)
        self.assertEqual(launch.call_args_list[-1].args[2], INCUMBENT)

    @patch.object(perf, 'ask', return_value=dict(recipe=PACKED, parent='trial1'))
    @patch.object(perf, 'launch')
    def test_separate_leases_reverify_the_screen(self, launch, ask):
        def sample(recipe, seed):
            ms = 700 if recipe == LARGE_BASE else (510 if recipe == PACKED else 550)
            result = fake_run(recipe, ms, seed=seed)
            result['info']['nparams'] = N
            return result

        def measure(folder, name, recipe, seed, *args, **kwargs):
            result = sample(recipe, seed)
            (folder/name).mkdir()
            write(folder/name/'verified.json', perf.compact(result))
            return result

        launch.side_effect = measure
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            source = Path(tmp)/'screen'
            source.mkdir()
            state = perf.run(source, 1, four=True, screen_only=True)
            self.assertFalse(state['complete'])
            self.assertEqual(state['finalist'], 'trial2')
            self.assertEqual(launch.call_count, 5)
            launch.reset_mock()
            ask.reset_mock()
            dest = Path(tmp)/'verify'
            dest.mkdir()
            with patch.object(perf, 'evaluate', side_effect=lambda path,r,s,*a,**kw: sample(r,s)):
                self.assertEqual(state, perf.replay(source))
                final = perf.run(dest, 1, four=True, screening=source)
                self.assertEqual(final, perf.replay(dest))
                self.assertEqual(final['accepted'], 'trial2')
                self.assertEqual([c.args[1] for c in launch.call_args_list],
                                 ['confirm_a1', 'confirm_b1', 'confirm_b2', 'confirm_a2', 'confirm_restart'])
                ask.assert_not_called()
                state['threshold'] = 1.3
                write(source/'campaign.json', state)
                tamper = Path(tmp)/'tamper'
                tamper.mkdir()
                with self.assertRaisesRegex(ValueError, 'screening decision differs'):
                    perf.run(tamper, 1, four=True, screening=source)
                self.assertEqual(launch.call_count, 5)
