"""Independent invariants for the December 17 Infra8 campaign, with no network or NPU."""
import io
import math
import statistics
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import evo8
import evo8_confirm
from evolve import read, sha
from infra8.policy import Controller, load, continuation, parse
from infra8.model import signature

ROOT=Path('evidence/ascend/infra8-20')


class PublishedInfra8(unittest.TestCase):
    def test_model_attribution_and_retry_receipts(self):
        cfg,bank=load(ROOT)
        screen=read(ROOT/'search.json')
        self.assertEqual(screen['rounds'],20)
        self.assertFalse(cfg['adaptive'])
        self.assertEqual(sha(ROOT/'r01.json'),sha(ROOT.parent/'infra8'/'probe.json'))
        for manifest in ROOT.glob('retry*.json'):
            retry=read(manifest)
            self.assertEqual(sha(Path('infra8_resume.py')),retry['launcher'])
            self.assertEqual(retry['model'],cfg['model'])
            self.assertEqual(retry['max_tokens'],cfg['output_limit'])
        seen=set()
        for idx,h in enumerate(screen['history'][2:],1):
            rows=screen['history'][:idx+1]
            ctrl=continuation(bank) if idx==1 else Controller(bank,rows,screen['calibration'])
            for f in ROOT.glob(h['id']+'.rejected.*.json'):
                self.assertEqual(len(read(f)['attempts']),4)
                with self.assertRaisesRegex(ValueError,'no valid portfolio'):
                    ctrl.run(f,offline=True)
            receipt=ctrl.run(ROOT/(h['id']+'.json'),offline=True)
            proposals=parse(receipt['attempts'][-1]['reply'],ctrl.seen)
            self.assertEqual(proposals[receipt['choice']]['program'],h['program'])
            self.assertEqual(receipt['model'],cfg['model'])
            sig=signature(h['program'])
            self.assertNotIn(sig,seen)
            seen.add(sig)

    def test_screen_and_training_consistency(self):
        with redirect_stdout(io.StringIO()):
            s=evo8.run_screen(ROOT,offline=True)
        self.assertEqual(len(s['history']),22)
        valid=[h for h in s['history'][2:] if h['score'] is not None]
        self.assertEqual(max(valid,key=lambda h:h['score'])['id'],s['finalist'])
        self.assertGreaterEqual(s['threshold'],1.02)
        for i in (0,1):
            fname=f'rank{i}.json'
            ref=read(ROOT/'native'/fname)
            for h in valid:
                row=read(ROOT/h['id']/fname)
                self.assertEqual(row['program'],h['program'])
                for field in ('audit','audit_state_sha256','final_state_sha256','work','nparams'):
                    self.assertEqual(row[field],ref[field],(i,h['id'],field))

    def test_paired_measurements_and_restore(self):
        dest=ROOT/'holdout'
        with redirect_stdout(io.StringIO()):
            s=evo8_confirm.run(ROOT,offline=True)
        self.assertTrue(s['complete'])
        for i in (0,1):
            fname=f'rank{i}.json'
            ref=read(dest/'native'/fname)
            screen=read(ROOT/'native'/fname)
            self.assertTrue({r['batch_hash'] for r in ref['audit']}.isdisjoint(
                            {r['batch_hash'] for r in screen['audit']}))
            for name in ('a1','a2','b1','b2'):
                row=read(dest/name/fname)
                for field in ('audit','audit_state_sha256','final_state_sha256','work','nparams'):
                    self.assertEqual(ref[field],row[field],(name,i,field))
            restored=read(dest/'restore'/fname)
            self.assertEqual(restored['audit'],ref['audit'][3:])
            self.assertEqual(restored['audit_state_sha256'],ref['audit_state_sha256'])
            oracle=read(dest/'b1'/fname)['oracle']
            self.assertEqual(oracle['tensors'],399)
            for key in ('max_abs','loss_abs','relative_l2'):
                self.assertEqual(oracle[key],0)
        abba=s['abba']
        for label,prefix in (('baseline','a'),('candidate','b')):
            windows=[w for j in (1,2) for w in read(dest/f'{prefix}{j}'/'rank0.json')['times']]
            self.assertEqual([len(w['step_ms']) for w in windows],[8]*6)
            ms=statistics.median(w['steady_ms'] for w in windows)
            p95=sorted(t for w in windows for t in w['step_ms'])[math.ceil(.95*48)-1]
            self.assertEqual(abba[label]['p95_ms'],p95)
            self.assertAlmostEqual(abba[label]['step_ms'],ms)
            self.assertAlmostEqual(abba[label]['tokens_s'],4096000/ms)
            self.assertAlmostEqual(abba[label]['mfu_pct'],100*47221407744*4096000/ms/(2*432e12))
        screen=read(ROOT/'search.json')
        score=next(h['score'] for h in screen['history'] if h['id']==s['finalist'])
        promoted=(min(score,abba['combined']['score'])>screen['threshold']
                  and min(abba['ab']['score'],abba['ba']['score'])>1
                  and abba['candidate']['p95_ms']<=1.05*abba['baseline']['p95_ms'])
        self.assertEqual(s['accepted'],s['finalist'] if promoted else 'anchor')
