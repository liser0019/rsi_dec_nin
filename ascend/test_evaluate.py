"""Negative tests for data identity, resume, timing and the independent ranking gate."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ascend.campaign import SEED, threshold
from ascend.evaluate import evaluate, paired
from ascend.task import BASE, SPLIT, WORK, validate_recipe
from ascend.test_checks import audit
from evolve import read, write


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        rows = audit()
        for row in rows:
            row['tokens'] = WORK['batch'] * WORK['seq']
        for rank in range(2):
            write(self.path/f'rank{rank}.json', dict(
                rank=rank, work=WORK, recipe=BASE, nparams=4, shard_size=2, device='NPU',
                torch='example', audit=[row for row in rows if row['rank'] == rank],
                resume_step=0, final_state_sha256=str(rank)*64, audit_state_sha256=str(rank)*64,
                times=[dict(steady_ms=20., e2e_ms=20., peak_gib=1., loss=2., norm=1.)]))
        self.ref = evaluate(self.path, BASE, SEED, 1)

    def _edit(self, rank, change):
        filename = self.path / f'rank{rank}.json'
        data = read(filename)
        change(data)
        write(filename, data)

    def test_recipe_is_data(self):
        for bad in (None, {}, dict(BASE, forward=True), dict(BASE, code='x'),
                    dict(BASE, backward=3), dict(BASE, backward=-1)):
            with self.assertRaises(ValueError):
                validate_recipe(bad)

    def test_reject_digest(self):
        self._edit(1, lambda x: x.update(audit_state_sha256='2'*64))
        with self.assertRaisesRegex(ValueError, 'digest'):
            evaluate(self.path, BASE, SEED, 1, self.ref)

    def test_bad_last_update(self):
        self._edit(0, lambda x: x.update(final_state_sha256='b'*64))
        with self.assertRaisesRegex(ValueError, 'end-of-run'):
            evaluate(self.path, BASE, SEED, 1, self.ref)

    def test_nonidentical_workload(self):
        self._edit(0, lambda x: x['work'].update(seq=32))
        with self.assertRaisesRegex(ValueError, 'workload'):
            evaluate(self.path, BASE, SEED, 1, self.ref)

    def test_timing_and_divergence(self):
        self._edit(0, lambda x: x['times'][0].update(norm=2.))
        with self.assertRaisesRegex(ValueError, 'disagree'):
            evaluate(self.path, BASE, SEED, 1, self.ref)
        self._edit(1, lambda x: x['times'][0].update(norm=2.))
        with self.assertRaisesRegex(ValueError, 'diverged'):
            evaluate(self.path, BASE, SEED, 1, self.ref)

    def test_resume(self):
        for rank in range(2):
            self._edit(rank, lambda x: x.update(resume_step=SPLIT, audit=x['audit'][SPLIT:], times=[]))
        good = evaluate(self.path, BASE, SEED, 0, self.ref, restart=True)
        self.assertEqual(max(good['audit']['comparison']['max_abs'].values()), 0)
        self._edit(0, lambda x: x['audit'][0].update(batch_hash='f'*64))
        with self.assertRaisesRegex(ValueError, 'batch_hash'):
            evaluate(self.path, BASE, SEED, 0, self.ref, restart=True)

    def test_paired(self):
        aa = paired(self.ref, self.ref)
        self.assertEqual(threshold(aa), 1.02)
        self.assertEqual(aa['score'], 1)
        with self.assertRaises(ValueError):
            paired(self.ref, dict(times=[]))
        slower = dict(times=[dict(steady_ms=25., e2e_ms=25.)])
        self.assertAlmostEqual(paired(self.ref, slower)['score'], .8)
        self.assertAlmostEqual(threshold(paired(self.ref, slower)), 1.4)
