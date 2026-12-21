"""Audit archived score changes and model provenance separately from the training code."""
import contextlib
import io
import statistics
import unittest
from pathlib import Path

import evo8
import evo8_confirm
from evo8_plan import ANCHOR, targets
from evolve import read,sha

ROOT=Path('evidence/ascend/evo20')


class ProvenanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(io.StringIO()):
            cls.screen=evo8.run_screen(ROOT,offline=True)
        cls.rows={h['id']:h for h in cls.screen['history']}

    def test_attempts_including_failed_retry(self):
        ledger=self.screen['history']
        attempts=0
        for idx,h in enumerate(ledger[2:],1):
            log=read(ROOT/(h['id']+'.json'))
            history=ledger[:idx+1]
            program=evo8.verify_proposal(log,history,idx)
            self.assertEqual(program,h['program'])
            self.assertEqual(h['parent'],log['parent'])
            self.assertEqual(log['model'],'dashscope/deepseek-v4.1-flash')
            for k in (0,1):
                self.assertEqual(program,read(ROOT/h['id']/f'rank{k}.json')['program'])
            attempts+=len(log['attempts'])
        (rejected,)=ROOT.glob('r15.rejected.*.json')
        log=read(rejected)
        for a in log['attempts']:
            with self.assertRaises(ValueError):
                evo8.parse(a['reply'],ledger[:16],2)
        self.assertEqual(len(log['attempts']),4)
        self.assertEqual(attempts+len(log['attempts']),33)
        (retry,)=ROOT.glob('retry*.json')
        self.assertEqual(read(retry)['launcher'],sha(Path('retry_evo8.py')))
        self.assertEqual([h['id'] for h in ledger if h['score'] is None],['r06','r07','r16'])

    def test_budget_and_reset(self):
        attempts=[a for path in ROOT.glob('r[0-9]*.json') for a in read(path)['attempts']]
        self.assertEqual(sum(a['usage']['total_tokens'] for a in attempts),160607)
        rejected=[a for a in attempts if 'rejected' in a]
        self.assertEqual(sum(a['rejected']=='duplicate program' for a in rejected),1)
        self.assertEqual(sum(a['usage']['completion_tokens']==2048 for a in rejected),12)
        for rank in (0,1):
            row=f'rank{rank}.json'
            base=read(ROOT/'native'/row)
            names=[name for name,h in self.rows.items() if h['score'] is not None]
            for name in [*names,'repeat','closing']:
                result=read(ROOT/name/row)
                for key in ('work','audit','audit_state_sha256','final_state_sha256'):
                    self.assertEqual(base[key],result[key],(name,rank,key))
                self.assertNotEqual(result['audit_state_sha256'],result['final_state_sha256'])

    def test_sum_comparisons(self):
        for a,b in [('anchor','r04'),('r01','r13'),('r02','r05'),('r03','r17')]:
            first,last=(self.rows[k]['program'] for k in (a,b))
            self.assertFalse(first['sum'])
            self.assertTrue(last['sum'])
            for key in ('rms','opt','chunks','retain'):
                self.assertEqual(first[key],last[key])
            for i in range(36):
                self.assertEqual(targets(first,i),targets(last,i))
        self.assertEqual(self.screen['finalist'],'r11')
        self.assertLess(self.rows['r11']['score'],self.screen['threshold'])

    def test_unfiltered_timing(self):
        holdout=ROOT/'holdout'
        outcome=read(holdout/'confirmation.json')
        seen=set()
        for rank in (0,1):
            seen.update(row['batch_hash'] for row in read(ROOT/'native'/f'rank{rank}.json')['audit'])
        self.assertEqual(len(seen),12)
        held=set()
        for rank in (0,1):
            held.update(row['batch_hash'] for row in read(holdout/'native'/f'rank{rank}.json')['audit'])
        self.assertEqual(len(held),12)
        self.assertTrue(held.isdisjoint(seen))
        for name,prefix in (('candidate','b'),('baseline','a')):
            windows=[w for i in (1,2) for w in read(holdout/f'{prefix}{i}'/'rank0.json')['times']]
            self.assertEqual([len(w['step_ms']) for w in windows],[8]*6)
            samples=sorted(x for w in windows for x in w['step_ms'])
            expected=outcome['abba'][name]
            ms=statistics.median(t['steady_ms'] for t in windows)
            self.assertEqual(ms,expected['step_ms'])
            self.assertEqual(samples[45],expected['p95_ms'])
            self.assertAlmostEqual(4096000/ms,expected['tokens_s'])
            self.assertAlmostEqual(100*47221407744*4096000/ms/(2*432e12),expected['mfu_pct'])

    def test_holdout_promotion(self):
        with contextlib.redirect_stdout(io.StringIO()):
            s=evo8_confirm.run(ROOT,offline=True)
        self.assertEqual(s['accepted'],'anchor')
        self.assertFalse(s['abba']['passed'])
        for name in ('baseline','candidate'):
            self.assertEqual(s['abba'][name]['step_samples'],48)
        for i in (0,1):
            def raw(name):
                return read(ROOT/'holdout'/name/f'rank{i}.json')
            ref=raw('native')
            for name in ('a1','a2','b1','b2'):
                row=raw(name)
                self.assertEqual(row['program'],ANCHOR if name[0]=='a' else self.rows['r11']['program'])
                for field in ('audit','audit_state_sha256','final_state_sha256','work'):
                    self.assertEqual(row[field],ref[field])
            self.assertEqual(raw('restore')['audit'],ref['audit'][3:])
            self.assertEqual(raw('restore')['audit_state_sha256'],ref['audit_state_sha256'])
            self.assertEqual(raw('b1')['oracle']['tensors'],399)
            self.assertEqual(raw('b1')['oracle']['max_abs'],0)
