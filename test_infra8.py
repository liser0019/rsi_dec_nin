"""Offline regression, adversarial inputs and full replay using temporary fixture directories."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import evo8
from evo8_plan import ANCHOR, validate
from evolve import read,write
from infra8 import policy
from infra8.patch import compile_body
from infra8.model import Posterior,calibration,mode,signature

ROOT=policy.DEFAULT
PROBE=ROOT.parent/'infra8'/'probe.json'
FUSED='g,u = gate_up(x)\nh = swiglu(g,u)\ny = down(h)\nreturn y'


def proposals(*plans):
    return json.dumps([dict(program=p,hypothesis='fixture') for p in plans])


class PatchTest(unittest.TestCase):
    def test_strict_mlp(self):
        self.assertEqual(compile_body(FUSED),('gate_up','swiglu','down'))
        for bad in [
            FUSED.replace('gate_up','__import__'), FUSED.replace('gate_up(x)','x.foo(x)'),
            FUSED.replace('g,u)','u,g)'), FUSED.replace('down(h)','down(h, lr=0)'),
            FUSED.replace('return y','return x'), FUSED.replace('return y','return y.data'),
            FUSED.replace('g,u =','x,u ='),FUSED.replace('return y','return y\nraise Exception()'),
            FUSED.replace('h =','junk = silu(g)\nh ='),FUSED.replace('h =','g = gate(x)\nh ='),
            'g=gate(x)\ns=silu(g)\nu=up(x)\nh=mul(s,u)\ny=down(h)\nreturn y',
            'z'*513,'',None,False]:
            with self.subTest(source=bad),self.assertRaises(ValueError):
                validate(dict(ANCHOR,mlp=bad))

    def test_behavior_equivalence(self):
        p=dict(ANCHOR,mlp=FUSED)
        q=dict(p,mlp=FUSED.replace('y','out'))
        self.assertEqual(signature(p),signature(q))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            policy.parse(proposals(p,q),[])
        with self.assertRaises(ValueError):
            evo8.parse(json.dumps(dict(program=p,hypothesis='x')),[],3)

    def test_calibration_uses_repeat_and_halves(self):
        w=dict(steady_ms=100,step_ms=[100]*8)
        a=dict(times=[w]*3)
        self.assertEqual(calibration(a,a)['promotion_ratio'],1)
        for b in [dict(times=[dict(w,steady_ms=104)]*3),
                  dict(times=[dict(w,step_ms=[96]*4+[104]*4)]*3)]:
            self.assertGreater(calibration(a,b)['promotion_ratio'],1.02)
        with self.assertRaises(ValueError):
            calibration(a,dict(times=[dict(w,step_ms=[0]*8)]))


class SearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank=policy.package(ROOT)
        cls.rows=cls.bank['rows']
        cls.noise=cls.bank['calibration']

    def controller(self,selector=policy.SOFT):
        return policy.Controller(dict(self.bank,rows=[],selector=selector),self.rows,self.noise)

    def test_diagnosis_no_holdout(self):
        self.assertEqual(self.bank,read(PROBE.parent/'doctor.json'))
        self.assertEqual(self.bank['diagnosis']['next_mode'],'escape')
        self.assertEqual(self.bank['diagnosis']['distinct_peak_gib'],[67.83])
        self.assertEqual(self.bank['usage']['attempts'],33)
        by_id={r['id']:r for r in self.rows}
        self.assertEqual(by_id['r16']['failure']['changed'],['rms'])
        self.assertEqual(by_id['r16']['failure']['nearest_passing'],'r05')
        self.assertTrue(by_id['r06']['failure']['before_first_update'])
        self.assertFalse(by_id['r07']['failure']['before_first_update'])
        request=self.controller().request(None)
        context=json.loads(request[-1]['content'])
        self.assertNotIn('holdout',str(request))
        self.assertNotIn('confirmation',str(request))
        self.assertEqual(context['history'][8]['failure']['step'],3)

    def test_real_api_provenance(self):
        log=self.controller(policy.HARD).run(PROBE,offline=True)
        self.assertEqual(log['program']['mlp'],FUSED)
        self.assertEqual(log['choice'],1)
        self.assertEqual(len(log['predictions']),3)
        with tempfile.TemporaryDirectory() as tmp:
            for key,value in [('choice',0),('program',ANCHOR),('parent','native')]:
                path=Path(tmp)/'tamper.json'
                write(path,dict(log,**{key:value}))
                with self.assertRaises(ValueError):
                    self.controller(policy.HARD).run(path,offline=True)

    def test_legacy_escape_excludes_schedule_only(self):
        a=dict(ANCHOR,f=[0,1,3])
        b=dict(ANCHOR,f=[0,2,1])
        with self.assertRaisesRegex(ValueError,'new operator|unseen operator'):
            self.controller(policy.HARD).choose(proposals(a,b))
        soft=self.controller()
        self.assertTrue(all(e['eligible'] for e in soft.choose(proposals(a,b))['predictions']))
        self.assertNotIn('必须尝试',soft.request(None)[0]['content'])
        c=dict(ANCHOR,retain=2)
        chosen=self.controller(policy.HARD).choose(proposals(a,c))
        self.assertEqual(chosen['program'],c)
        self.assertFalse(chosen['predictions'][0]['eligible'])
        self.assertEqual([mode(self.rows[:i],self.noise) for i in (2,3,4,5)],
                         ['warm','diversify','explore','escape'])

    def test_posterior_ignores_invalid_points(self):
        plans=[dict(ANCHOR,sum=True)]
        a=Posterior(self.rows,plans,.001).predictions
        b=Posterior([r for r in self.rows if r['score']],plans,.001).predictions
        self.assertEqual(a,b)
        self.assertGreater(a[0]['log_gain'],0)
        self.assertLess(a[0]['uncertainty'],.01)

    def test_end_to_end_screen_and_replay(self):
        # Mock only the gateway and the seed bank. Reuse actual archived rank files, including
        # a failed candidate. No synthetic claim of new execution or access to holdout data.
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)/'test'
            with patch.object(policy,'package',return_value=dict(self.bank,rows=self.rows[:2])):
                policy.init(root,rounds=2,adaptive=True)
            for name,src in [('native','native'),('anchor','anchor'),('repeat','repeat'),
                             ('r01','r04'),('r02','r16'),('closing','closing')]:
                shutil.copytree(ROOT/src,root/name)
            replies=[('[]',dict(total_tokens=10))]
            for src in ('r04','r16'):
                p=read(ROOT/src/'rank0.json')['program']
                replies.append((proposals(p,dict(ANCHOR,f=[0,1,2])),dict(total_tokens=12)))
            with patch.object(policy,'longer_reply',side_effect=replies),patch.dict(os.environ):
                result=evo8.run_screen(root,'fake-secret')
                self.assertNotIn('OPENMLE_LLM_API_KEY',os.environ)
            self.assertNotIn('fake-secret',(root/'r01.json').read_text())
            self.assertEqual(result['finalist'],'r01')
            self.assertEqual(result['analysis']['tokens'],34)
            self.assertEqual(result['history'][-1]['failure']['field'],'loss')
            self.assertEqual(result,evo8.run_screen(root,offline=True))
            cfg=read(root/'infra.json')
            write(root/'infra.json',dict(cfg,adaptive=False))
            with self.assertRaisesRegex(ValueError,'contract drift'):
                evo8.run_screen(root,offline=True)

    def test_oom_recovery_fresh_worker_no_score(self):
        import evo8_report
        from infra8.model import oom_from_log
        self.assertIsNone(oom_from_log('unrelated CPU out of memory'))
        started=[]
        class Worker:
            def __init__(self,out,queue):
                self.q=queue
                self.out=out
                self.log=queue/'worker.log'
                self.log.touch()
                self.exit=None
                started.append(queue)
            def poll(self):
                if self.exit is None:
                    job=read(self.q/'job0.json')
                    if job['name']=='r01':
                        self.log.write_text('NPU out of memory. Tried to allocate 512 MiB')
                        self.exit=1
                    else:
                        if job['name']!='closing':
                            raise AssertionError(job)
                        if not (self.q/'done0.json').exists():
                            for f in (ROOT/'closing').glob('rank*.json'):
                                shutil.copy(f,self.out/'closing'/f.name)
                            write(self.q/'done0.json','closing')
                return self.exit
            @property
            def returncode(self):
                return self.exit
            def wait(self,timeout):
                return 0
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)/'test'
            policy.init(root,rounds=1,first_probe=PROBE)
            for name in ('native','anchor','repeat'):
                shutil.copytree(ROOT/name,root/name)
            with patch.object(policy,'longer_reply',side_effect=AssertionError('unexpected gateway call')), \
                    patch.object(evo8,'worker',side_effect=lambda out,q,seed:Worker(out,q)), \
                    patch.dict(os.environ,EVO_MINUTES='30'),patch.object(evo8.time,'sleep'):
                result=evo8.run_screen(root,'fake-key')
            self.assertEqual(len(set(started)),2)
            self.assertEqual(result['history'][-1]['mode'],'imported')
            self.assertTrue(result['history'][-1]['parent'].startswith('prior/'))
            self.assertIsNone(result['finalist'])
            self.assertEqual(result['history'][-1]['failure'],dict(kind='npu_oom',requested_gib=.5))
            self.assertEqual(result,evo8.run_screen(root,offline=True))
            self.assertIn('显存不足',evo8_report.render(root))
            self.assertIsNone(policy.package(root)['rows'][-1]['score'])
