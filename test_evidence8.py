"""Cross-check the published 8B evidence independently of proposal order and headline metrics."""
import contextlib
import io
import math
import statistics
import unittest
from pathlib import Path

from ascend import perf
from ascend.task import EIGHT, EIGHT_BASE
from evolve import read


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'evidence/ascend/perf-8b'


def raw(name, rank=0):
    return read(DATA / name / f'rank{rank}.json')


class PublishedEightTest(unittest.TestCase):
    def test_sources_and_lineage(self):
        first, more, final = [read(DATA/(k+'.json')) for k in ('screen', 'extension', 'campaign')]
        self.assertEqual(first['files'], more['screening_files'])
        self.assertEqual(more['files'], final['screening_files'])
        for state in (first, more, final):
            with contextlib.redirect_stdout(io.StringIO()):
                replay = perf.run(DATA, state['rounds'], archive=state, eight=True,
                                  screen_only=state.get('screen_only', False))
            self.assertEqual(replay, state)
            # Source hashes in the archive are historical. Only compare critical files
            # across stages so that later development can still replay these records.
            for key in ('worker', 'task', 'optim', 'metrics', 'large_propose', 'evaluate', 'oracle', 'checks'):
                p = f'ascend/{key}.py'
                self.assertEqual(state['files'][p], first['files'][p])
        self.assertEqual(first['trials'][-1]['failure'], 'runtime_error')
        for early, retry in zip(first['trials'], more['trials']):
            self.assertEqual(early['proposal'], retry['proposal'])
            if 'failure' not in early:
                self.assertEqual(early, retry)
        for key in ('history', 'trials', 'aa', 'threshold', 'bridge', 'finalist'):
            self.assertEqual(more[key], final[key])
        proposals = [t['proposal'] for t in final['trials']]
        self.assertEqual([p['operation'] for p in proposals], ['Transfer', 'Improve', 'Improve']+['Ablation']*3)
        for p in proposals:
            if p['operation']=='Improve':
                self.assertEqual(p['model'], 'dashscope/deepseek-v4.1-flash')
                self.assertGreater(p['usage']['total_tokens'], 0)
            else:
                self.assertNotIn('model', p)
        self.assertEqual(final['finalist'], final['accepted'])
        self.assertEqual(final['accepted'], 'trial6')
        self.assertEqual(proposals[-1]['operation'], 'Ablation')

    def test_holdout_and_identical_updates(self):
        search, held = set(), set()
        for rank in (0, 1):
            for original, names, hashes in [
                ('base', ('repeat', 'bridge', *[f'trial{i}' for i in range(1,7)]), search),
                ('confirm_a1', ('confirm_b1', 'confirm_b2', 'confirm_a2'), held),
            ]:
                ref = raw(original, rank)
                self.assertEqual(ref['recipe'], EIGHT_BASE)
                hashes.update(step['batch_hash'] for step in ref['audit'])
                for name in names:
                    other = raw(name, rank)
                    for field in ('work','audit','audit_state_sha256','final_state_sha256','nparams','shard_size'):
                        self.assertEqual(other[field], ref[field], (rank,name,field))
                    self.assertNotEqual(other['audit_state_sha256'], other['final_state_sha256'])
            for whole, restart in (('base','restart'), ('confirm_b1','confirm_restart')):
                ref, resumed = raw(whole, rank), raw(restart, rank)
                self.assertEqual(ref['audit'][3:], resumed['audit'])
                self.assertEqual(ref['audit_state_sha256'], resumed['final_state_sha256'])
                self.assertEqual(ref['oracle']['tensors'],399)
                for key in ('loss_abs','max_abs','relative_l2'):
                    self.assertEqual(ref['oracle'][key],0)
        self.assertEqual((len(search),len(held)), (12,12))
        self.assertTrue(search.isdisjoint(held))

    def test_unfiltered_holdout_timing(self):
        outcome = read(DATA/'campaign.json')['confirmation']
        for kind, label in (('baseline','a'),('candidate','b')):
            windows = []
            for index in (1,2):
                name = f'confirm_{label}{index}'
                row = raw(name)
                self.assertEqual(row['work'], dict(EIGHT,seed=8123))
                self.assertEqual(len(row['times']),3)
                self.assertEqual(row['times'],raw(name,1)['times'])
                windows.extend(row['times'])
            steps = sorted(x for w in windows for x in w['step_ms'])
            self.assertTrue(all(len(w['step_ms'])==8 for w in windows))
            self.assertEqual(len(steps),48)
            ms = statistics.median(t['steady_ms'] for t in windows)
            summary = outcome[kind]
            self.assertEqual(ms,summary['step_ms'])
            self.assertEqual(steps[math.ceil(len(steps)*0.95)-1],summary['p95_ms'])
            self.assertAlmostEqual(4096*1000/ms, summary['tokens_s'])
            self.assertAlmostEqual(4096*47_221_407_744*1000/ms/(2*432e12)*100, summary['mfu_pct'])
