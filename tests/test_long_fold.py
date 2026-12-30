import unittest
from unittest.mock import patch
from chain_lab import merge
from chain_lab.engine import ChainLab


class LongFold(unittest.TestCase):
    def run_fold(self, unlimited):
        engine = ChainLab(model='', quiet_mode=True)
        engine.context_length = 100
        if unlimited:
            engine.chain_merge_timeout = None
        previous = merge.SEPARATOR.join(['anchor','a ' * 200,'b ' * 200])
        with patch.object(merge, 'time') as clock, patch.object(merge, 'call_merge', return_value='fold'):
            clock.monotonic.side_effect = [0, 1, 200]
            return merge.parse_chain(merge.merge_chain(engine, previous, 'latest'))

    def test_explicit_unlimited_accepts_late_result(self):
        self.assertEqual(self.run_fold(True)[1], (1, 'fold'))

    def test_default_rejects_late_result(self):
        self.assertEqual(len(self.run_fold(False)), 4)
