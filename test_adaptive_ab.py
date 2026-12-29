import contextlib
import io
from itertools import groupby
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import adaptive_ab as exp
from adaptive_schedule import decide
from evo8_plan import NATIVE
from evolve import read,write
from test_fast_ab import proposals


def mode(rows,sigma=.003):
    return decide(rows,0,dict(sigma_pair=sigma))


def row(i,v=1.11,ok=True):
    return dict(id='r'+str(i),ok=ok,score=v,block=0)


class Modes(unittest.TestCase):
    def test_trapped_and_recovery(self):
        rows=[row(i) for i in range(30)]
        seq=[mode(rows[:i])['mode'] for i in range(len(rows))]
        self.assertEqual(seq[:8],['warm','diversify','explore','refine','escape','escape','refine','refine'])
        self.assertEqual(max(len(list(g)) for k,g in groupby(seq) if k=='escape'),2)
        m=mode(rows[:4]+[row(5,1.20)])
        self.assertEqual((m['mode'],m['remaining']),('refine',2))

    def test_calibrated_progress(self):
        h=[row(1),row(2,1.112),row(3,1.114)]
        self.assertEqual(mode(h)['reference'],'r1')
        nxt=h+[row(4,1.118)]
        self.assertEqual(mode(nxt)['reference'],'r4')
        self.assertEqual(mode(nxt,.01)['reference'],'r1')
        self.assertEqual(mode(h+[row(4,2.,False)])['reference'],'r1')
        self.assertEqual(decide(nxt,1,{'sigma_pair':.01})['reference'],'native')
        with self.assertRaises(ValueError):
            mode([],float('nan'))

    def test_shared_pair_replay(self):
        # Same program per arm: rejected and passed. Re-evaluate the real archived rank files.
        import shutil
        from infra8.policy import DEFAULT
        import evo8
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            write(root/'cold-ab.json',exp.manifest())
            f=root/'p1'
            write(f/'cold-ab.json',exp.manifest())
            for name in ('s0n1','s0n2'):
                shutil.copytree(DEFAULT/'native',f/name)
                write(f/name/'clock.json',dict(name=name,seed=evo8.SEED,program=NATIVE,seconds=42.))
            from test_fast_ab import PrefixTests
            fixture=PrefixTests()
            fixture.root=f
            fixture.ref=evo8.validate_result(DEFAULT,'native',NATIVE,evo8.SEED)
            _,bad,_=fixture.fixture('r06','DD01')
            folder,good,_=fixture.fixture('r04','DE02')
            for rank in (0,1):
                shutil.copy(DEFAULT/'r04'/f'rank{rank}.json',folder)
            u=dict(prompt_tokens=3,completion_tokens=4,total_tokens=7)
            replies=[(proposals(p,dict(NATIVE,b=[1]*3)),u) for p in (bad,good)]
            with patch.object(exp,'BLOCK',2),patch.object(exp.ab,'short_reply',side_effect=replies) as api, \
                 contextlib.redirect_stdout(io.StringIO()):
                study=exp.run(root,0,'test')
                self.assertEqual(study,exp.run(root,0,None))
                self.assertEqual(api.call_count,2)
                self.assertEqual(study['physical'],2)
                for arm in 'DE':
                    first,second=study['arms'][arm]
                    self.assertTrue(first['early'])
                    self.assertTrue(second['ok'])
                    self.assertEqual(second['tokens'],14)
                self.assertEqual(study['api']['total_tokens'],14)
                path=f/'E02.json'
                write(path,dict(read(path),mode='escape'))
                with self.assertRaisesRegex(ValueError,'reproduce'):
                    exp.run(root,0,None)


if __name__=='__main__':
    unittest.main()
