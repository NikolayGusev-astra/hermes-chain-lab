import unittest
from unittest.mock import patch

from chain_lab import merge
from chain_lab.engine import ChainLab
from chain_lab.merge import SEPARATOR, merge_chain


def engine(window=100_000):
    obj = ChainLab(model='', quiet_mode=True)
    obj.context_length = window
    return obj


class TreeTests(unittest.TestCase):
    def test_restart_with_quoted_delimiters(self):
        first = 'начало' + SEPARATOR + 'still first'
        latest = 'before' + SEPARATOR + 'after'
        obj = engine()
        obj._record_summary_success(first)
        saved = obj._with_summary_prefix(obj._previous_summary)
        restored = engine()
        restored._previous_summary = restored._strip_summary_prefix(saved)
        restored._record_summary_success(latest)
        text = restored._previous_summary
        self.assertTrue(text.startswith(obj._previous_summary + SEPARATOR))
        self.assertEqual(merge.parse_chain(text), [(0, first), (0, latest)])
        prompt = restored._build_summary_prompt('new', 100, None, '', True)
        self.assertTrue(prompt[-1]['content'].endswith(latest))

    def test_promotions_and_restart(self):
        leaves = [str(i) + ' original note' * 20 for i in range(4)]
        left, right = 'left ' * 10, 'right ' * 10
        first = ' preserved  '
        previous = SEPARATOR.join([first, *leaves])
        with patch.object(merge, 'call_merge',
                          side_effect=[left.strip(), right.strip(), 'both']) as call:
            text = merge_chain(engine(100), previous, 'latest')
        self.assertTrue(text.startswith(first + SEPARATOR))
        self.assertEqual(merge.parse_chain(text), [(0, first), (2, 'both'), (0, 'latest')])
        self.assertEqual([c.args[1][-1]['content'] for c in call.call_args_list], [
            SEPARATOR.join(leaves[:2]), SEPARATOR.join(leaves[2:]),
            left.strip() + SEPARATOR + right.strip(),
        ])
        with patch.object(merge, 'call_merge') as call:
            appended = merge_chain(engine(100), text, 'end')
            self.assertTrue(appended.startswith(text + SEPARATOR))
            call.assert_not_called()

    def test_large_legacy_anchor_is_not_rewritten(self):
        obj = engine(100)
        anchor = 'old goal ' * 50
        obj._previous_summary = anchor
        obj._record_summary_success('new')
        self.assertTrue(obj._previous_summary.startswith(anchor + SEPARATOR))
        self.assertEqual(merge.parse_chain(obj._previous_summary), [(0, anchor), (0, 'new')])

    def test_exact_threshold_before_and_after_merge(self):
        previous = SEPARATOR.join(['first'] + ['note ' * 60] * 4)
        appended = merge_chain(engine(), previous, 'latest')
        quoted = 'a' + SEPARATOR + '[Chain Lab depth=8 chars=1]\nb'
        with patch.object(merge, 'call_merge', return_value=quoted) as call:
            with patch.object(merge, 'tokens', return_value=33):
                self.assertEqual(merge_chain(engine(100), previous, 'latest'), appended)
                call.assert_not_called()
            with patch.object(merge, 'tokens', side_effect=lambda s: 34 if s == appended else 33):
                text = merge_chain(engine(100), previous, 'latest')
            self.assertEqual(merge.parse_chain(text), [
                (0, 'first'), (1, quoted), (0, 'note ' * 60), (0, 'note ' * 60), (0, 'latest'),
            ])
            call.assert_called_once()

    def test_failed_second_merge_keeps_entire_append(self):
        previous = SEPARATOR.join(['anchor'] + ['history ' * 50] * 4)
        appended = merge_chain(engine(), previous, 'latest')
        for failure in (TimeoutError(), RuntimeError(), ' ', 'long ' * 500):
            with self.subTest(failure=type(failure)), patch.object(
                merge, 'call_merge', side_effect=['short', failure]
            ) as call:
                self.assertEqual(merge_chain(engine(100), previous, 'latest'), appended)
                self.assertEqual(call.call_count, 2)
        with patch.object(merge, 'call_merge', side_effect=merge.AuxiliaryExplicitCancellation):
            with self.assertRaises(merge.AuxiliaryExplicitCancellation):
                merge_chain(engine(100), previous, 'latest')

    def test_shared_deadline_late_result_is_not_published(self):
        previous = SEPARATOR.join(['anchor'] + ['history ' * 50] * 4)
        appended = merge_chain(engine(), previous, 'latest')
        with patch.object(merge, 'time') as clock:
            clock.monotonic.return_value = 10.0

            def delayed(*args):
                clock.monotonic.return_value += 90.0
                return 'short'

            with patch.object(merge, 'call_merge', side_effect=delayed) as call:
                self.assertEqual(merge_chain(engine(100), previous, 'latest'), appended)
            self.assertEqual([(c.args[2], c.args[4]) for c in call.call_args_list],
                             [(10.0, 190.0), (10.0, 190.0)])

    def test_truncated_frame_is_opaque(self):
        broken = '[Chain Lab depth=1 chars=oops]\n' + SEPARATOR.join(['fragment'] * 4)
        with patch.object(merge, 'call_merge') as call:
            text = merge_chain(engine(100), broken, 'next')
            call.assert_not_called()
        self.assertEqual(merge.parse_chain(text), [(0, broken), (0, 'next')])
