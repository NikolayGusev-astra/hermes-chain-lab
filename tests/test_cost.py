import unittest
from chain_lab.cost import Option, choose


class CostTest(unittest.TestCase):
    def test_engine_cost_chooses_late_and_keeps_edges(self):
        from unittest.mock import patch
        from chain_lab import merge
        from chain_lab.engine import ChainLab
        obj = ChainLab(model='', quiet_mode=True)
        obj.context_length = 100
        obj.chain_merge_policy = 'cost_aware'
        group = [merge._frame(i, ch * 500) for i, ch in zip([1, 1, 2, 0, 0], 'abcde')]
        previous = merge.SEPARATOR.join(['anchor', *group])
        with patch.object(merge, 'call_merge', return_value='fold'):
            text = merge.merge_chain(obj, previous, 'tail')
        self.assertTrue(text.startswith(merge.SEPARATOR.join(['anchor', *group[:3]])))
        self.assertEqual(merge.parse_chain(text)[-2:], [(1,'fold'),(0,'tail')])

    def test_equal_folds_keep_prefix(self):
        a = Option((1, 3), 2000, 500, 3000, 1400)
        b = Option((3, 5), 2000, 500, 500, 1400)
        self.assertEqual(choose([a,b], 0, False), b.span)
        self.assertEqual(choose([a,b], 3, False), a.span)

    def test_expensive_decode_loses_despite_prefix(self):
        a = Option((1, 3), 2000, 500, 3000, 1400)
        b = Option((3, 5), 2400, 900, 0, 1400)
        self.assertEqual(choose([a,b], 0, False), a.span)

    def test_defer_only_once_near_threshold(self):
        a = Option((1, 3), 2000, 500, 3000, 1400)
        self.assertIsNone(choose([a], 0, True))
        self.assertEqual(choose([a], 1, True), a.span)

    def test_negligible_savings(self):
        a = Option((1, 3), 2000, 500, 3000, 1400)
        b = Option((3, 5), 10, 5, 0, 1)
        self.assertEqual(choose([a,b], 0, False), a.span)
