"""No gateway or hardware required."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cold_ab as ab
from evo8_plan import NATIVE
from evolve import read, write
from infra8.model import Posterior


def portfolio(*plans):
    return json.dumps([dict(program=p,hypothesis='test') for p in plans])


class PairedSearch(TestCase):
    def setUp(self):
        self.base = dict(id='native',program=NATIVE,feedback='passed',metrics={},score=1.)
        self.noise = dict(sigma_pair=.01,escape_ratio=1.02)
        self.one = dict(NATIVE,f=[1]*3)
        self.two = dict(NATIVE,opt='local')
        self.reply = portfolio(self.one,self.two)
        self.usage = dict(total_tokens=8,prompt_tokens=5,completion_tokens=3)

    def test_same_cold_context_no_warm_start(self):
        plain, guided = [ab.ColdChoice([self.base],self.noise,g) for g in (False,True)]
        self.assertEqual(plain.request(None),guided.request(None))
        self.assertEqual(json.loads(guided.request(None)[1]['content'])['history'][0]['program'],NATIVE)
        self.assertEqual(plain.choose(self.reply)['program'],guided.choose(self.reply)['program'])
        self.assertEqual(guided.parent,'native')
        self.assertEqual(guided.anchor,NATIVE)
        self.assertEqual(Posterior([self.base],[NATIVE],.01,anchor=NATIVE).predictions[0],
                         dict(log_gain=0.,uncertainty=0.))

    def test_production_choice_without_cross_task_history(self):
        rows = [self.base,dict(self.base,id='r1',program=self.one,parent='native',score=1.10)]
        plain, guided = [ab.ColdChoice(rows,self.noise,g) for g in (False,True)]
        options = portfolio(dict(NATIVE,b=[2]*3),self.two)
        self.assertEqual(plain.choose(options)['choice'],0)
        self.assertEqual(guided.choose(options)['choice'],1)
        self.assertNotIn('parent',json.loads(plain.request(None)[1]['content']))
        ctx = json.loads(guided.request(None)[1]['content'])
        self.assertEqual(set(ctx),{'mode','workload','history','parent','previous_error'})
        self.assertEqual(ctx['mode'],'diversify')
        for ctrl in (plain,guided):
            with self.assertRaises(ValueError):
                ctrl.choose(self.reply)
            with self.assertRaises(ValueError):
                ctrl.choose(portfolio(self.two,dict(NATIVE,opt='packed'),dict(NATIVE,opt='bulk')))

    def test_threshold_is_strict_and_latency_guard_is_inclusive(self):
        for score,p95,passed in [(None,2,False),(1.20,10,False),(1.21,105,True),(1.3,106,False)]:
            row = dict(score=score,metrics=dict(p95_ms=p95))
            self.assertEqual(ab.hit(row,1.20,dict(p95_ms=100)),passed)

    def test_usage_retries_and_offline_replay(self):
        ctrl = ab.ColdChoice([self.base],self.noise,False)
        with TemporaryDirectory() as td, patch.dict(os.environ,{}):
            path = Path(td)/'r1.json'
            with patch.object(ab,'longer_reply',side_effect=[('oops',self.usage),(self.reply,self.usage)]):
                log = ab.propose(path,ctrl,'temporary')
            self.assertEqual(ab.cost([log]),dict(rounds=1,calls=2,prompt_tokens=10,completion_tokens=6,total_tokens=16))
            self.assertNotIn('temporary',path.read_text())
            self.assertEqual(log,ab.propose(path,ctrl,None))
            data = read(path)
            data['choice']=1
            write(path,data)
            with self.assertRaisesRegex(ValueError,'selection replay mismatch'):
                ab.propose(path,ctrl,None)


class Comparisons(TestCase):
    def test_miss_does_not_become_a_time_to_target(self):
        from cold_report import analyze
        def row(n,score):
            return dict(run=n,score=score,metrics=dict(p95_ms=10),
                        cost=dict(rounds=1,calls=1,prompt_tokens=5,completion_tokens=3,total_tokens=8))
        pairs = [dict(A=[row('one',1.21)],B=[row('two',1.18)]),
                 dict(A=[row('three',1.23)],B=[row('four',1.25)])]
        study = dict(base=dict(p95_ms=10),pairs=pairs,holdout={k:dict(passed=k!='four') for k in ['one','three','four']})
        result = analyze(study)
        self.assertEqual(result['screen15']['matched'],2)
        self.assertEqual(result['screen20']['matched'],1)
        self.assertEqual(result['confirmed20']['matched'],0)
        self.assertNotIn('savings_pct',result['confirmed20'])
        self.assertEqual(result['confirmed20']['observed']['B']['total_tokens'],16)

    def test_excluded_option_match_requires_identical_program_in_same_pair(self):
        from cold_report import selection_audit
        with TemporaryDirectory() as td:
            root = Path(td)
            plan = dict(NATIVE,f=[1]*3)
            b = dict(run='p1B2',choice=1,parent='native')
            write(root/'p1B2.json',dict(
                attempts=[dict(reply=portfolio(plan,dict(NATIVE,opt='packed')))],
                predictions=[dict(eligible=False,utility=.1),dict(eligible=True,utility=.01)]))
            one = dict(A=[{},dict(run='p1A2',program=plan,score=1.21)],B=[{},b])
            two = dict(A=[{},dict(run='p2A2',program=plan,score=1.20)],B=[{}])
            study = dict(pairs=[one,two])
            audit = selection_audit(root,study)
            self.assertEqual(audit[0]['matches'],[dict(run='p1A2',score=1.21)])
            self.assertEqual(audit[0]['rule'],'机制族筛选')
            one['A'][1]['program'] = dict(plan,retain=2)
            self.assertFalse(selection_audit(root,study)[0]['matches'])
