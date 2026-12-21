"""Pure CPU safety, provenance and scheduling tests for the 8B search."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import evo8
from evo8_plan import validate, schedule, targets, ANCHOR, NATIVE
from evolve import read


def response(p):
    return json.dumps(dict(program=p,hypothesis="交叉测量待验证"))


class PlanTest(unittest.TestCase):
    def test_schedule_at_edges_and_retention(self):
        p=validate(dict(ANCHOR,retain=2,f=[1,2,3],b=[3,2,1]))
        self.assertEqual(targets(p,0),([1],[],True))
        self.assertEqual(targets(p,12),([13,14],[11,10],True))
        self.assertEqual(targets(p,34),([35],[33],False))
        self.assertEqual(targets(p,35),([],[],False))
        for bad in [dict(p,retain=3),dict(p,b=[-1]*3),dict(p,f=[True]*3),dict(p,opt='abc'),
                    dict(p,chunks=2,opt='local'),dict(p,rms=0),dict(p,lr=.001)]:
            with self.assertRaises(ValueError):
                validate(bad)

    def test_code_compiled_for_every_layer(self):
        plan=dict(ANCHOR,code='(1 if i%2 else 2, 3 if i < 18 else 1)')
        del plan['f'],plan['b']
        parsed=evo8.parse(response(plan),[],2)['program']
        self.assertEqual(parsed['f'],[2,2,2])
        self.assertEqual(parsed['b'],[3,3,1])
        self.assertEqual(targets(parsed,17),([18],[16,15,14],True))
        self.assertEqual(targets(parsed,18),([19,20],[17],True))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            evo8.parse(response(dict(plan,code='(2,2)')),[dict(program=ANCHOR)],2)

    def test_untrusted_syntax_and_hidden_branches(self):
        for code in ['(1, open("foo"))','(i,1)','[0,0]','(1 if i<36 else print(i),0)',
                     '(3 if i != 23 else 4,0)','(i.__class__,1)','(1//0,2)','(1,True)',
                     '(1,2); raise ValueError', '(i%2,globals())','(1,2)'*100]:
            with self.subTest(code=code),self.assertRaises(ValueError):
                schedule(code)
        with self.assertRaises(ValueError):
            evo8.parse('{"program":{},"program":{}}',[],0)

    def test_stage_and_anti_repetition(self):
        history=[dict(program=ANCHOR)]
        for phase,p in ((0,ANCHOR),(0,dict(ANCHOR,chunks=2)),(1,dict(ANCHOR,f=[1]*3)),
                        (2,dict(ANCHOR,opt='bulk'))):
            with self.assertRaises(ValueError):
                evo8.parse(response(p),history,phase)
        good=dict(ANCHOR,b=[0,2,1])
        self.assertEqual(evo8.parse(response(good),history,0)['program'],good)

    @patch.object(evo8.evo,'_select',return_value=('anchor',{}))
    @patch.object(evo8.evo,'_chat')
    def test_gateway_answer_must_match_and_rejections_are_logged(self,chat,select):
        p=dict(ANCHOR,b=[2,1,1])
        history=[dict(id='anchor',program=ANCHOR,score=1.,feedback='passed')]
        chat.side_effect=[(response(ANCHOR),{}),(response(p),{'total_tokens':100})]
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ):
            path=Path(d)/'answer.json'
            evo8.generate(history,1,'fake-private',path)
            self.assertNotIn('OPENMLE_LLM_API_KEY',os.environ)
            self.assertNotIn('fake-private',path.read_text())
            self.assertNotIn('8123',path.read_text())
            log=read(path)
            self.assertEqual(evo8.verify_proposal(log,history,1),p)
            self.assertEqual(len(log['attempts']),2)
            log['program']['chunks']=4
            with self.assertRaisesRegex(ValueError,'answer changed'):
                evo8.verify_proposal(log,history,1)
            log=read(path)
            log['attempts'][0]['messages'][1]['content']='other'
            with self.assertRaisesRegex(ValueError,'input changed'):
                evo8.verify_proposal(log,history,1)
