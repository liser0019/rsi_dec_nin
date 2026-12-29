"""CPU-only checks for the production soft selector and long paired experiment."""
import io
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import cold_ab as ab
from evo8_plan import NATIVE
from evolve import write, read
from infra8 import policy
import long_ab as exp


def payload(*ps):
    return json.dumps([dict(program=p,hypothesis='test') for p in ps])


class SelectorRegression(unittest.TestCase):
    def setUp(self):
        self.native = dict(id='native',program=NATIVE,feedback='passed',score=1.,metrics={})
        self.trials = [self.native,
                       dict(id='r01',program=dict(NATIVE,opt='foreach',retain=2,rms=True,sum=True,
                                                 f=[1]*3,b=[1]*3),score=None,metrics=None,
                            feedback='numeric_failure'),
                       dict(id='r02',program=dict(NATIVE,opt='foreach',f=[1]*3,b=[1]*3),
                            score=None,metrics=None,feedback='numeric_failure')]
        self.noise = dict(sigma_pair=.021374929,escape_ratio=1.04)
        self.prefetch = dict(NATIVE,f=[1]*3,b=[1]*3)
        self.reply = payload(self.prefetch,dict(NATIVE,opt='local'))

    def test_p2b3_original_decision_and_repair(self):
        old,new = [exp.Choice(self.trials,self.noise,a) for a in 'BC']
        self.assertEqual(old.request(None),new.request(None))
        hard = old.choose(self.reply)
        soft = new.choose(self.reply)
        self.assertEqual(hard['choice'],1)
        self.assertFalse(hard['predictions'][0]['eligible'])
        self.assertEqual(soft['program'],self.prefetch)
        self.assertTrue(all(p['eligible'] for p in soft['predictions']))
        self.assertEqual(soft['predictions'][0]['utility'],.06928204)
        self.assertEqual(soft['predictions'][1]['utility'],.0225)
        self.assertEqual(soft['predictions'][1]['novelty_bonus'],policy.NOVELTY_CAP)

    def test_never_waive_validation(self):
        ctrl = exp.Choice(self.trials,self.noise,'C')
        for p in [NATIVE,self.prefetch,dict(NATIVE,retain=6),dict(NATIVE,unknown=True)]:
            with self.assertRaises(ValueError):
                ctrl.choose(payload(self.prefetch,p))
        for mode in ['warm','refine','escape','diversify','explore']:
            ctrl.mode=mode
            result = ctrl.choose(payload(self.prefetch,dict(NATIVE,b=[1]*3)))
            self.assertTrue(all(e['eligible'] for e in result['predictions']))

    def test_receipts_shared_on_equal_input_only(self):
        usage=dict(prompt_tokens=3,completion_tokens=4,total_tokens=7)
        data=dict(usage=usage,choices=[dict(message=dict(content=self.reply))])
        def fake(req,timeout):
            params = json.loads(req.data)
            self.assertEqual(params['thinking'],dict(type='disabled'))
            self.assertEqual(params['max_tokens'],6144)
            return io.BytesIO(json.dumps(data).encode())
        with tempfile.TemporaryDirectory() as td,patch.dict(ab.os.environ,OPENMLE_LLM_BASE_URL='https://example.com/v1'):
            with patch.object(ab.urllib.request,'urlopen',side_effect=fake) as api:
                for key in ('test-only',None):
                    cache={}
                    for arm in 'BCA':
                        ctrl=exp.Choice(self.trials,self.noise,arm)
                        path=Path(td)/(arm+'.json')
                        receipt=exp.portfolio(path,ctrl,key,cache)
                        self.assertEqual(receipt['attempts'][0]['origin'],'A.0' if arm=='A' else 'B.0')
                        self.assertNotIn('test-only',path.read_text())
                self.assertEqual(api.call_count,2)
                data=read(path)
                write(path,dict(data,choice=1))
                with self.assertRaises(ValueError):
                    exp.portfolio(path,ctrl,None,{})

    def test_stage_boundaries_and_offline_replay(self):
        from contextlib import redirect_stdout
        # Artificial data only to check indexing, manifests, stage resume and cost accounting.
        def fake_reply(messages,key,config):
            context = json.loads(messages[-1]['content'])
            round_no=len(context['history'])
            p = dict(NATIVE,f=[1,round_no//4,round_no%4],b=[1]*3)
            q = dict(p,opt='bulk',chunks=2**(round_no%4),retain=(0,1,2,4)[round_no//4])
            return payload(p,q),dict(prompt_tokens=3,completion_tokens=4,total_tokens=7)
        ref = dict(info={},hashes=['a'],final_hashes=['b'])
        metrics = dict(tokens_s=100.,p95_ms=10.,stage_ms={},mfu_pct=10.)
        def observation(bench,ref,p,name,history,base):
            return dict(feedback='passed',score=1.22,metrics=dict(metrics,tokens_s=122.))
        with tempfile.TemporaryDirectory() as td,redirect_stdout(io.StringIO()), \
             patch.object(exp.Bench,'measure',return_value=ref), \
             patch.object(exp,'pooled',return_value=metrics), \
             patch.object(exp,'evaluate',side_effect=observation), \
             patch.object(exp,'calibration',return_value=self.noise), \
             patch.object(ab,'short_reply',side_effect=fake_reply) as mock:
            root=Path(td)
            write(root/'cold-ab.json',exp.manifest())
            for i in range(2):
                exp.run(root,i,'fake')
            count=mock.call_count
            exp.run(root,1,None)
            self.assertEqual(mock.call_count,count)
            study=read(root/'stage1.json')
            self.assertEqual(study['api']['calls'],count)
            self.assertEqual(study['api']['total_tokens'],count*7)
            for rows in study['arms'].values():
                self.assertEqual(len(rows),10)
                self.assertEqual(rows[-1]['tokens'],70)
                self.assertEqual(rows[-1]['block'],1)
            self.assertEqual(len(exp.finalists(study)[1]),1)
