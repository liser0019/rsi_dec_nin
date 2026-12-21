"""Offline contract tests for the untied 8B workload and profile-aware search."""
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
from ascend.task import (EIGHT, EIGHT_BASE, EIGHT_PARAMS, FOUR, FOUR_WINNER, STAGES,
                         fsdp_units, validate_eight)
from ascend.test_checks import audit
from ascend.test_perf import fake_run
from evolve import read, write

HEAD = dict(FOUR_WINNER, split_head=True)


class EightTest(unittest.TestCase):
    def test_untied_embedding_and_gqa(self):
        sample = fake_run(EIGHT_BASE, 500)
        metrics = summarize(EIGHT, sample['times'], EIGHT_PARAMS, 'Ascend950DT_9582', 32)
        self.assertEqual(metrics['linear_flops_per_token'], 45_408_583_680)
        self.assertEqual(metrics['attention_flops_per_token'], 1_812_824_064)
        self.assertEqual(metrics['global_tokens'], 4096)
        self.assertEqual(metrics['tokens_s'], 8192)
        self.assertEqual(metrics['flops_per_step'], 47_221_407_744*4096)
        with self.assertRaisesRegex(ValueError, 'parameter count'):
            summarize(dict(EIGHT, tied=True), sample['times'], EIGHT_PARAMS, 'Ascend950DT_9582', 32)

    def test_head_boundaries_and_layer_selection(self):
        self.assertEqual(len(large_propose.EIGHT_GRID), 38)
        for recipe in large_propose.EIGHT_GRID:
            self.assertEqual(validate_eight(recipe), recipe)
            self.assertEqual('lm_head' in fsdp_units(recipe, EIGHT), recipe['split_head'])
        with self.assertRaises(ValueError):
            fsdp_units(HEAD, FOUR)
        units = fsdp_units(dict(HEAD, partial=True), EIGHT)
        self.assertFalse(units['model.layers.{18-35}']['reshard_after_forward'])
        self.assertEqual(units['model.layers.{0-17}'], {})
        for bad in [dict(HEAD, split_head=1), dict(HEAD, optimizer='foreach'), dict(HEAD, extra=True),
                    dict(EIGHT_BASE, partial=True), dict(HEAD, backward=1), dict(HEAD, partial=1)]:
            with self.assertRaises(ValueError):
                validate_eight(bad)

    @patch.object(large_propose.evo, '_chat')
    def test_model_sees_numeric_profiles_only(self, chat):
        chat.return_value = (json.dumps(dict(recipe=HEAD, hypothesis='输出头独立分片')), {})
        data = dict.fromkeys(STAGES, 123.0)
        history = [dict(id='base', parent=None, recipe=EIGHT_BASE, score=1., feedback='passed'),
                   dict(id='trial1', parent='base', recipe=FOUR_WINNER, score=1.4,
                        feedback='passed', metrics=dict(stage_ms=dict(data, secret='private')))]
        self.assertEqual(large_propose.propose(history, EIGHT)['recipe'], HEAD)
        user = json.loads(chat.call_args.args[0][1]['content'])
        self.assertEqual(user['workload'], EIGHT)
        self.assertEqual(user['history'][1]['metrics']['stage_ms'], data)
        self.assertNotIn('private', json.dumps(user))
        self.assertNotIn(FOUR_WINNER, user['untried'])

    def test_profile_sample_validation_and_scoring(self):
        rows = audit()
        for row in rows:
            row['tokens'] = 2048
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(2):
                write(root/f'rank{rank}.json', dict(
                    rank=rank, recipe=EIGHT_BASE, work=EIGHT, nparams=EIGHT_PARAMS,
                    shard_size=EIGHT_PARAMS//2, torch='test', device='Ascend950DT_9582',
                    cube_cores=32, memory_bytes=96*2**30, resume_step=0,
                    audit_state_sha256=str(rank)*64, final_state_sha256=str(rank)*64,
                    profile=[dict.fromkeys(STAGES, v + rank) for v in (1, 3, 2)],
                    audit=[r for r in rows if r['rank']==rank], times=[dict(
                        steady_ms=500, e2e_ms=501, peak_gib=75, step_ms=[500]*8, loss=12, norm=4)]))
            def check():
                return evaluate(root, EIGHT_BASE, EIGHT['seed'], 1, large=True, eight=True)
            actual = check()
            self.assertEqual(actual['stage_ms'], dict.fromkeys(STAGES, 3))
            self.assertEqual(perf.pooled(actual)['tokens_s'], 8192)
            name = root/'rank1.json'
            sample = read(name)
            sample['profile'][0]['forward_ms'] = -1
            write(name, sample)
            with self.assertRaisesRegex(ValueError, 'profile'):
                check()

    @patch.object(perf, 'ask', return_value=dict(recipe=HEAD, parent='trial1'))
    @patch.object(perf, 'launch')
    def test_predecessor_then_ai_then_held_out_abba(self, launch, ask):
        def measure(folder, name, recipe, seed, *args, **kwargs):
            self.assertTrue(kwargs['eight'])
            ms = 700 if recipe == EIGHT_BASE else (510 if recipe == HEAD else 550)
            run = fake_run(recipe, ms, seed=seed)
            run['info']['nparams'] = EIGHT_PARAMS
            run['stage_ms'] = dict.fromkeys(STAGES, ms / 4)
            (folder/name).mkdir()
            write(folder/name/'verified.json', perf.compact(run))
            return run
        launch.side_effect = measure
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            state = perf.run(root, 1, eight=True)
            self.assertEqual(state['accepted'], 'trial2')
            self.assertEqual(state['trials'][0]['proposal']['source'], 'perf-4b/trial3')
            self.assertEqual(state['history'][1]['recipe'], FOUR_WINNER)
            self.assertEqual(state['confirmation']['candidate']['global_tokens'], 4096)
            page = report.render(root)
            self.assertIn('Qwen3-8B', page)
            self.assertIn('独立输出头', page)
            self.assertEqual(ask.call_count, 1)

    def test_extension_preserves_proposals_and_skips_duplicates(self):
        retry = dict(id='trial2', failure='runtime_error',
                     proposal=dict(recipe=dict(FOUR_WINNER, partial=True), parent='base', operation='Improve'))
        state = dict(work=EIGHT, screen_only=True, trials=[
            dict(id='trial1', proposal=dict(recipe=FOUR_WINNER)), retry])
        trials = perf.extension_trials(state)
        self.assertEqual(len(trials), 4)
        self.assertEqual(trials[1]['proposal'], retry['proposal'])
        self.assertNotIn('failure', trials[1])
        self.assertEqual(retry['failure'], 'runtime_error')
        self.assertTrue(all(t['proposal']['operation'] == 'Ablation' for t in trials[2:]))
        for trial in trials:
            self.assertIn(trial['proposal']['recipe'], large_propose.EIGHT_GRID)
        for changed in (dict(state, work=FOUR), dict(state, screen_only=False)):
            with self.assertRaises(ValueError):
                perf.extension_trials(changed)

    @patch.object(perf, 'ask', return_value=dict(recipe=HEAD, parent='base', operation='Improve'))
    def test_recover_interrupted_trial_and_gate_baseline_drift(self, ask):
        import subprocess
        launches = []

        def measure(folder, name, recipe, seed, *args, **kwargs):
            launches.append(name)
            (folder/name).mkdir()
            if folder.name == 'screen' and name == 'trial2':
                raise subprocess.CalledProcessError(1, name)
            ms = 500 if name != 'bridge' or folder.name != 'drift' else 600
            run = fake_run(recipe, ms if recipe == EIGHT_BASE else 450, seed=seed)
            run['info']['nparams'] = EIGHT_PARAMS
            run['stage_ms'] = dict.fromkeys(STAGES, ms/4)
            write(folder/name/'verified.json', perf.compact(run))
            return run

        def check(folder, *args, **kwargs):
            return dict(read(folder/'verified.json'), rows=[])

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(perf, 'launch', measure), patch.object(perf, 'evaluate', check):
            screen, drift, extended, confirm = [Path(tmp)/p for p in ('screen', 'drift', 'extend', 'confirm')]
            for folder in (screen, drift, extended, confirm):
                folder.mkdir()
            old = perf.run(screen, 1, eight=True, screen_only=True)
            self.assertEqual(old['trials'][1]['failure'], 'runtime_error')
            with self.assertRaisesRegex(ValueError, 'baseline drift'):
                perf.run(drift, 4, eight=True, screen_only=True, screening=screen, extend=True)
            launches.clear()
            new = perf.run(extended, 4, eight=True, screen_only=True, screening=screen, extend=True)
            self.assertEqual(launches, ['bridge', 'trial2', 'trial3', 'trial4', 'trial5'])
            self.assertIn('result', new['trials'][1])
            self.assertEqual(perf.replay(extended), new)
            self.assertEqual(perf.replay(screen), old)
            launches.clear()
            accepted = perf.run(confirm, 4, eight=True, screening=extended)
            self.assertEqual(launches, ['confirm_a1', 'confirm_b1', 'confirm_b2', 'confirm_a2', 'confirm_restart'])
            self.assertEqual(perf.replay(confirm), accepted)
            self.assertEqual(accepted['bridge']['score'], 1)
            self.assertEqual(ask.call_count, 1)
            self.assertIn('换卡基线', report.render(confirm))
            self.assertIn('trial3 对照', report.render(confirm))
            self.assertNotIn('trial3 AI', report.render(confirm))

    def test_configurable_lease_uses_pool_and_defaults_to_thirty(self):
        import os
        import subprocess
        import submit4

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool = root/'npu-run'
            pool.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            pool.chmod(0o700)
            env = {'PATH': tmp + ':/bin:/usr/bin', 'RSI_MODEL': '8b'}
            for requested in (None, '25', '30', '1', '0', '31','45','60', '61', 'a', '45 --detach'):
                options = {} if requested is None else {'RSI_LEASE_MINUTES': requested}
                p = subprocess.run(['bash', 'ascend/scale.sh', 'runs/sample'], env=dict(env, **options),
                                   stdin=subprocess.DEVNULL, capture_output=True, text=True)
                if requested in (None, '25', '30', '1'):
                    self.assertEqual(p.returncode, 0, p.stderr)
                    self.assertEqual(p.stdout.splitlines()[:5], ['submit', '2', '--minutes', requested or '30', '--'])
                else:
                    self.assertEqual(p.returncode, 2)
                    self.assertFalse(p.stdout)
            for duration in (True, -1, 0, 31, 60, 61, 1.5):
                with self.assertRaises(ValueError):
                    submit4.start('sample', 0, b'', minutes=duration)
            with patch.object(submit4, '__file__', str(root/'submit4.py')), \
                    patch.object(submit4.subprocess, 'Popen') as popen, redirect_stdout(io.StringIO()):
                submit4.start('run01', 0, b'', minutes=25, extend_from='prior', model='8b')
                self.assertEqual(popen.call_args.kwargs['env']['RSI_LEASE_MINUTES'], '25')
                self.assertEqual(popen.call_args.args[0][-2:], ['--extend-from', 'runs/prior'])
