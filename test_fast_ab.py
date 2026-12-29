"""CPU-only policy and two-rank regression tests for the reject-only fast screen."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import fast_report

import evo8
from evo8_plan import NATIVE
from evolve import read, write
import fast_ab as fast
import fast_gate as gate
from infra8.policy import DEFAULT


def proposals(*programs):
    return json.dumps([dict(program=p,hypothesis='test') for p in programs])


class PairTests(unittest.TestCase):
    def setUp(self):
        rows=[dict(id='native',program=NATIVE,score=1.,metrics={},feedback='passed')]
        self.c,self.d=(fast.Choice(rows,{'sigma_pair':.01},arm) for arm in 'CD')
        self.a,self.b=dict(NATIVE,b=[1,1,1]),dict(NATIVE,retain=2)

    def test_same_guidance_same_nonduplicate_ranking(self):
        self.assertEqual(self.c.request(None),self.d.request(None))
        for pair in [(self.a,self.b),(self.b,self.a)]:
            a,b=[x.choose(proposals(*pair)) for x in (self.c,self.d)]
            self.assertEqual(a,{k:b[k] for k in a})
            self.assertEqual(b['kept_indices'],[0,1])

    def test_only_drop_duplicates_and_retain_api_index(self):
        for i,pair in enumerate([(self.a,NATIVE),(NATIVE,self.a)]):
            reply=proposals(*pair)
            with self.assertRaisesRegex(ValueError,'duplicate'):
                self.c.choose(reply)
            result=self.d.choose(reply)
            self.assertEqual(result['choice'],i)
            self.assertEqual(result['program'],self.a)
            self.assertEqual(result['kept_indices'],[i])
            self.assertEqual(result['discarded'],[dict(index=1-i,reason='history')])
        repeat=self.d.choose(proposals(self.a,self.a))
        self.assertEqual(repeat['choice'],0)
        self.assertEqual(repeat['discarded'],[dict(index=1,reason='same_reply')])

    def test_schema_still_strict(self):
        for bad in (proposals(NATIVE,NATIVE),proposals(self.a),proposals(self.a,self.b,NATIVE),
                    proposals(self.a,dict(self.b,retain=True)),proposals(self.a,dict(self.b,opt='bogus')),
                    proposals(self.a,dict(self.b,code='return (1,1)')),
                    proposals(self.a,self.b).replace('"rms":','"rms": true, "rms":',1)):
            with self.assertRaises(ValueError):
                self.d.choose(bad)


class PrefixTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.bench=fast.Bench(self.root,False)
        self.ref=evo8.validate_result(DEFAULT,'native',NATIVE,evo8.SEED)

    def fixture(self,src,run):
        folder=self.root/run
        for rank in (0,1):
            raw=read(DEFAULT/src/f'rank{rank}.json')
            p=raw['program']
            write(folder/f'prefix{rank}.json',dict(rank=rank,program=p,seed=evo8.SEED,
                                                   audit=raw['audit'][:3]))
        verdict=gate.decision(folder,p,evo8.SEED,gate.prefix(self.ref))
        write(folder/'verdict.json',verdict)
        write(folder/'clock.json',dict(program=p,seed=evo8.SEED,name=run,seconds=12.))
        return folder,p,verdict

    def test_stopped_failures_are_unscored_and_replayed(self):
        for src,run in [('r06','D01'),('r07','D02')]:
            folder,p,result=self.fixture(src,run)
            self.assertTrue(result['stop'])
            self.assertFalse((folder/'rank0.json').exists())
            row=fast.exp.evaluate(self.bench,self.ref,p,run,[],{})
            self.assertEqual(row['feedback'],'numeric_failure')
            self.assertIsNone(row['metrics'])
            self.assertIsNone(row['score'])
            write(folder/'verdict.json',dict(result,stop=False))
            with self.assertRaisesRegex(ValueError,'changed prefix'):
                fast.exp.evaluate(self.bench,self.ref,p,run,[],{})

    def test_prefix_alone_can_never_pass(self):
        folder,p,result=self.fixture('r04','D03')
        self.assertFalse(result['stop'])
        with self.assertRaises(FileNotFoundError):
            self.bench.measure('D03',p,evo8.SEED,self.ref)
        for rank in (0,1):
            shutil.copy(DEFAULT/'r04'/f'rank{rank}.json',folder)
        obs=self.bench.measure('D03',p,evo8.SEED,self.ref)
        self.assertEqual(obs['final_hashes'],self.ref['final_hashes'])
        raw=read(folder/'rank1.json')
        write(folder/'rank1.json',dict(raw,final_state_sha256='0'*64))
        with self.assertRaisesRegex(ValueError,'end-of-run state'):
            self.bench.measure('D03',p,evo8.SEED,self.ref)

    def test_wrong_rank_or_batch_cannot_be_scored_as_a_numeric_failure(self):
        folder,p,result=self.fixture('r06','D04')
        raw=read(folder/'prefix1.json')
        raw['audit'][1]['batch_hash']='1'*64
        write(folder/'prefix1.json',raw)
        with self.assertRaisesRegex(ValueError,'batches'):
            fast.exp.evaluate(self.bench,self.ref,p,'D04',[],{})
        write(folder/'prefix1.json',dict(raw,rank=0))
        with self.assertRaisesRegex(ValueError,'incompatible'):
            fast.exp.evaluate(self.bench,self.ref,p,'D04',[],{})

    def test_shared_reply_independent_stops_and_cost_replay(self):
        # Deliberately use a recorded failure for both, then a valid identical choice.
        for name,src in [('s0n1','native'),('s0n2','native'),('C01','r06')]:
            shutil.copytree(DEFAULT/src,self.root/name)
            p=read(DEFAULT/src/'rank0.json')['program']
            write(self.root/name/'clock.json',dict(seed=evo8.SEED,program=p,name=name,seconds=40.))
        _,bad,_=self.fixture('r06','D01')
        folder,good,_=self.fixture('r04','D02')
        for rank in (0,1):
            shutil.copy(DEFAULT/'r04'/f'rank{rank}.json',folder)
        usage=dict(prompt_tokens=3,completion_tokens=4,total_tokens=7)
        other=dict(NATIVE,b=[1]*3)
        replies=[(proposals(bad,other),usage),(proposals(good,other),usage)]
        write(self.root/'cold-ab.json',fast.manifest())
        with patch.object(fast,'BLOCK',2),patch.object(fast.ab,'short_reply',side_effect=replies) as api, \
             contextlib.redirect_stdout(io.StringIO()):
            study=fast.run(self.root,0,'fake')
            self.assertEqual(study,fast.run(self.root,0,None))
            self.assertEqual(api.call_count,2)
        report,rows=fast_report.summarize(self.root,study)
        self.assertEqual(len(rows),4)
        self.assertEqual(report['physical'],3)
        self.assertEqual(report['shared'],['D02'])
        self.assertEqual(report['paired'][0]['full_result'],'numeric_failure')
        self.assertEqual(report['api']['total_tokens'],14)
        self.assertEqual(report['arms']['D']['tokens'],14)
        self.assertIn('28.0 秒',fast_report.render(study,report))

    def test_scope(self):
        p=dict(NATIVE,b=[1]*3)
        self.assertIn('prefix',self.bench.job('D01',p,evo8.SEED,self.ref))
        for name,seed in [('C01',evo8.SEED),('hn1',evo8.HOLDOUT),('h0r0',evo8.HOLDOUT)]:
            self.assertNotIn('prefix',self.bench.job(name,p,seed,self.ref))
        with self.assertRaisesRegex(ValueError,'unscoped'):
            self.bench.job('D01',p,evo8.HOLDOUT,self.ref)


if __name__=='__main__':
    unittest.main()
