"""Offline checks for the large-model proposal boundary."""
import io
import json
import os
import unittest
from unittest.mock import patch

from ascend import large_propose as p
from ascend.task import LARGE, LARGE_BASE


def _reply(recipe):
    return json.dumps(dict(recipe=recipe, hypothesis='仅保留权重可省去反向聚合。'))


class LargeProposals(unittest.TestCase):
    def setUp(self):
        self.metrics = dict(mfu_pct=18.5, step_ms=240., p95_ms=264., tokens_s=34000., peak_gib=32.)
        self.base = dict(id='private-base', parent=None, recipe=LARGE_BASE, score=1., feedback='passed',
                         metrics=dict(self.metrics, path='private-log', e2e_ms=101))
        self.failed = dict(id='failed', parent=self.base['id'], recipe=p.GRID[0], score=None,
                           feedback='private traceback', metrics=None)

    @patch.object(p.evo.urllib.request, 'urlopen')
    def test_payload(self, request):
        response = dict(choices=[dict(message=dict(content=_reply(p.GRID[1])))],
                        usage=dict(total_tokens=112, text='private'))
        request.return_value = io.BytesIO(json.dumps(response).encode())
        with patch.dict(os.environ, OPENMLE_LLM_API_KEY='private-placeholder',
                        OPENMLE_LLM_BASE_URL='https://example.invalid/v1'):
            result = p.propose([self.base, self.failed], dict(LARGE, api_key='private-key'))
        body = request.call_args.args[0].data
        self.assertNotIn(b'private', body)
        payload = json.loads(json.loads(body)['messages'][1]['content'])
        self.assertEqual(payload['workload'], LARGE)
        self.assertEqual(payload['history'][0]['metrics'], self.metrics)
        self.assertEqual(payload['history'][1]['feedback'], 'unknown')
        self.assertEqual(payload['parent'], LARGE_BASE)
        self.assertNotIn(self.failed['recipe'], payload['untried'])
        self.assertNotIn(LARGE_BASE, payload['untried'])
        self.assertEqual(result['parent'], self.base['id'])
        self.assertEqual(result['recipe'], p.GRID[1])
        self.assertEqual(result['usage'], dict(total_tokens=112))
        self.assertEqual(result['model'], p.evo.MODEL)
        self.assertEqual(result['selection']['utilities'][0]['probability'], 1)

    @patch.object(p.evo, '_chat')
    def test_retry(self, chat):
        candidate = p.GRID[0]
        for bad in (LARGE_BASE, dict(candidate, keep=1), dict(candidate, forward=True),
                    dict(candidate, backward=1), dict(candidate, optimizer='shell'),
                    dict(candidate, code='forbidden'), None):
            chat.side_effect = [(_reply(bad), {'total_tokens': 10}), (_reply(candidate), {'total_tokens': 8})]
            result = p.propose([self.base], LARGE)
            self.assertEqual(result['recipe'], candidate)
            self.assertEqual(result['attempts'], 2)
            self.assertEqual(result['usage']['total_tokens'], 18)

    @patch.object(p.evo, '_chat', return_value=('invalid', {}))
    def test_rejection(self, chat):
        with self.assertRaises(ValueError):
            p.propose([dict(self.base, score=float('inf'))], LARGE)
        with self.assertRaises(ValueError):
            p.propose([self.base, dict(self.failed, recipe=dict(LARGE_BASE, extra=0))], LARGE)
        seen = [dict(self.failed, id=str(i), recipe=r) for i, r in enumerate(p.GRID) if r != LARGE_BASE]
        with self.assertRaisesRegex(ValueError, 'exhausted'):
            p.propose([self.base, *seen], LARGE)
        chat.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, 'No valid untested proposal'):
            p.propose([self.base], LARGE)
        self.assertEqual(chat.call_count, 2)


if __name__ == '__main__':
    unittest.main()
