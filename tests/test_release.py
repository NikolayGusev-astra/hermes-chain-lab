import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from chain_lab import merge, thinking
from chain_lab.engine import ChainLab


class ReleaseTests(unittest.TestCase):
    def test_truncated_pair_not_resubmitted_after_backoff(self):
        engine = ChainLab(model='test', quiet_mode=True)
        self.assertEqual(engine.chain_merge_policy, 'cost_aware')
        engine.context_length = 100
        source = merge.SEPARATOR.join(['anchor', 'left ' * 60, 'right ' * 60])
        with patch.object(merge, 'call_merge', side_effect=[RuntimeError('finish_reason=length'), 'ok']) as send:
            for i in range(3):
                result = merge.merge_chain(engine, source, 'tail')
                self.assertTrue(result.startswith(source))
            self.assertEqual(send.call_count, 1)
            self.assertEqual(len(engine._chain_truncated[0]), 32)
            engine._chain_failed_pair = None
            engine.chain_compaction_thinking = True
            self.assertEqual(merge.parse_chain(merge.merge_chain(engine, source, 'tail'))[1], (1, 'ok'))

    def test_unknown_routes_inherit(self):
        client = SimpleNamespace(base_url='https://example.test/v1')
        req = {'model': 'DeepSeek-Flash'}
        with patch.dict(os.environ, CHAIN_LAB_THINKING_BASE_URL=''):
            self.assertIs(thinking.chat_request(client, req, False), req)
