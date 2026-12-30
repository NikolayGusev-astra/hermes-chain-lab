import unittest
from unittest.mock import patch

from chain_lab import merge
from chain_lab.engine import ChainLab
from chain_lab.merge import SEPARATOR, merge_chain, parse_chain, parse_lineage


def engine(policy='cache_aware'):
    obj = ChainLab(model='', quiet_mode=True)
    obj.context_length = 100
    if policy is not None:
        obj.chain_merge_policy = policy
    return obj


def two_runs(n=80):
    return SEPARATOR.join([
        ' anchor ', merge._frame(1, 'a ' * 80), merge._frame(1, 'b ' * 80),
        merge._frame(2, 'barrier'), merge._frame(0, 'c ' * n), merge._frame(0, 'd ' * n),
    ])


class CacheAwareTests(unittest.TestCase):
    @patch.object(merge, 'call_merge', return_value='merged')
    def test_equal_runs_keep_longest_prefix(self, call):
        previous = two_runs()
        for policy in ('oldest',):
            text = merge_chain(engine(policy), previous, 'latest')
            self.assertEqual(parse_chain(text), [
                (0, ' anchor '), (2, 'merged'), (2, 'barrier'),
                (0, 'c ' * 80), (0, 'd ' * 80), (0, 'latest'),
            ])
        text = merge_chain(engine(), previous, 'latest')
        self.assertEqual(merge_chain(engine(None), previous, 'latest'), text)
        self.assertTrue(text.startswith(previous.rsplit(SEPARATOR, 2)[0] + SEPARATOR))
        self.assertEqual(call.call_args.args[1][-1]['content'], SEPARATOR.join(['c ' * 80, 'd ' * 80]))
        self.assertEqual(parse_chain(text)[4:], [(1, 'merged'), (0, 'latest')])
        self.assertEqual(parse_lineage(text)[4][3], 2)

    @patch.object(merge, 'call_merge', return_value='merged')
    def test_never_fragment_the_only_run(self, call):
        previous = SEPARATOR.join(['anchor', 'small', 'tiny', 'x ' * 500])
        text = merge_chain(engine(), previous, 'latest')
        self.assertEqual(parse_chain(text), [(0, 'anchor'), (1, 'merged'), (0, 'latest')])
        self.assertEqual(parse_lineage(text)[1][3], 3)

    @patch.object(merge, 'call_merge', return_value='merged')
    def test_small_late_run_cannot_displace_old_pair(self, call):
        text = merge_chain(engine(), two_runs(20), 'latest')
        self.assertEqual(parse_chain(text)[1], (2, 'merged'))

    @patch.object(merge, 'call_merge', return_value='merged')
    def test_continuous_appends_eventually_merge_old_pair(self, call):
        obj = engine()
        text = two_runs()
        for _ in range(3):
            text = merge_chain(obj, text, 'e ' * 80)
            self.assertEqual(parse_chain(text)[1], (1, 'a ' * 80))
            text += SEPARATOR + merge._frame(0, 'f ' * 80)
        self.assertEqual(parse_chain(merge_chain(obj, text, 'latest'))[1], (2, 'merged'))
