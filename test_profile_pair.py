import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock
from contextlib import contextmanager

from evo8_plan import NATIVE
from evolve import write
import profile_pair as tracing


class Model:
    def __init__(self):
        self.ends=0

    def register_forward_pre_hook(self,fn):
        self.forward=fn
        self.handle=Mock()
        return self.handle

    def on_step_end(self):
        self.ends+=1


class TestTrace(unittest.TestCase):
    def test_scope_and_detach(self):
        model=Model()
        events=[]
        @contextmanager
        def fake(folder):
            events.append(('start',model.ends))
            obj=Mock()
            obj.step.side_effect=lambda:events.append(('step',model.ends))
            try:
                yield obj
            finally:
                events.append(('end',model.ends))
        with tracing.training_trace(model,None,fake):
            for _ in range(36):
                model.forward(model,())
                model.on_step_end()
        self.assertEqual(events,[('start',6)]+[('step',i) for i in range(7,17)]+[('end',16)])
        self.assertNotIn('on_step_end',vars(model))
        self.assertEqual(model.ends,36)
        model.handle.remove.assert_called_once()

    def test_abort(self):
        model=Model()
        with self.assertRaisesRegex(RuntimeError,'failure'):
            with tracing.training_trace(model,None):
                raise RuntimeError('failure')
        self.assertNotIn('on_step_end',vars(model))
        model.handle.remove.assert_called_once()

    def test_collect_requires_lease(self):
        from unittest.mock import patch
        with patch.dict(tracing.os.environ,{},clear=True),self.assertRaisesRegex(ValueError,'lease'):
            tracing.collect(Path('relative'),None)

    def test_receipt_provenance_and_totals(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            plan=dict(NATIVE,f=[1]*3)
            data=dict(choice=1,program=plan,attempts=[dict(reply=json.dumps([dict(program=NATIVE),dict(program=plan)]))])
            write(p/'receipt.json',data)
            self.assertEqual(tracing.proposal(p/'receipt.json'),plan)
            write(p/'receipt.json',dict(data,choice=0))
            with self.assertRaisesRegex(ValueError,'unmatched'):
                tracing.proposal(p/'receipt.json')
            (p/'op_statistic.csv').write_text('OP Type,Total Time(us)\nA,3000\nA,2000\nB,500\n')
            file=p/'step_trace_time.csv'
            file.write_text('Step,'+','.join(tracing.COLUMNS)+'\n'+''.join(f'{i},10000,2000,1000,0\n' for i in range(5)))
            ops,steps=tracing.summary(p)
            self.assertEqual(ops,dict(A=1000.,B=100.))
            self.assertEqual(steps['Computing'],10.)
            file.write_text('Step\n0\n')
            with self.assertRaisesRegex(ValueError,'five'):
                tracing.summary(p)


if __name__=='__main__':
    unittest.main()
