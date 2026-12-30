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

    def test_group_lineage_and_restart(self):
        leaves = [str(i) + ' original note' * 20 for i in range(4)]
        first = ' preserved  '
        previous = SEPARATOR.join([first, *leaves])
        merged = 'record ' * 30 + 'end'
        with patch.object(merge, 'call_merge', return_value=merged) as call:
            text = merge_chain(engine(100), previous, 'latest')
            call.assert_called_once()
            self.assertEqual(call.call_args.args[1][-1]['content'], SEPARATOR.join(leaves))
            again = merge_chain(engine(100), previous, 'other')
        self.assertTrue(text.startswith(first + SEPARATOR))
        _, (depth, body, parents, count), last = merge.parse_lineage(text)
        self.assertEqual((depth, body, count), (1, merged, 4))
        self.assertEqual(last, (0, 'latest', (), 1))
        self.assertEqual(len(set(parents)), 4)
        self.assertEqual(merge.parse_lineage(again)[1][2], parents)
        antique = '[Chain Lab depth=1 chars=3]\nold'
        self.assertEqual(merge.parse_lineage(antique), [(1, 'old', (), 1)])
        previous = text.rsplit(SEPARATOR, 1)[0] + SEPARATOR + antique
        with patch.object(merge, 'call_merge', return_value='both'):
            promoted = merge_chain(engine(100), previous, 'end')
        depth, body, direct, count = merge.parse_lineage(promoted)[1]
        self.assertEqual((depth, body, len(direct), count), (2, 'both', 2, 5))
        self.assertTrue(set(direct).isdisjoint(parents))

    def test_oldest_run_only_preserves_other_wires(self):
        prefix = 'anchor' + SEPARATOR + '[Chain Lab depth=3 chars=1]\nx'
        suffix = SEPARATOR.join(['[Chain Lab depth=2 chars=1]\ny', '  a ', 'b '])
        previous = SEPARATOR.join([prefix, *['note ' * 30] * 3, suffix])
        with patch.object(merge, 'call_merge', return_value='ok') as call:
            text = merge_chain(engine(100), previous, 'latest')
        call.assert_called_once()
        self.assertTrue(text.startswith(prefix + SEPARATOR))
        self.assertIn(SEPARATOR + suffix + SEPARATOR, text)
        self.assertEqual(merge.parse_lineage(text)[2][3], 3)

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
                (0, 'first'), (1, quoted), (0, 'latest'),
            ])
            call.assert_called_once()

    def test_retry_rebudgets_and_preserves_dropped_suffix(self):
        leaves = [str(i) + ' note' * 40 for i in range(8)]
        previous = SEPARATOR.join(['anchor', *leaves])
        with patch.object(merge, 'call_merge', side_effect=[
            RuntimeError('finish_reason=length'), 'long ' * 500, 'ok'
        ]) as call:
            text = merge_chain(engine(1150), previous, 'latest')
        prompts = [c.args[1] for c in call.call_args_list]
        self.assertEqual([p[1]['content'] for p in prompts],
                         [SEPARATOR.join(leaves[:n]) for n in (8, 4, 2)])
        self.assertEqual(len({p[0]['content'] for p in prompts}), 3)
        self.assertEqual(merge.parse_chain(text)[2:-1], [(0, x) for x in leaves[2:]])

    def test_call_limit_and_pair_backoff(self):
        obj = engine(100)
        previous = SEPARATOR.join(['anchor'] + ['history ' * 50] * 32)
        with patch.object(merge, 'call_merge', return_value='long ' * 5000) as call:
            self.assertEqual(merge_chain(obj, previous, 'latest'), merge_chain(engine(), previous, 'latest'))
            self.assertEqual(call.call_count, 4)
        pair = SEPARATOR.join(['anchor'] + ['history ' * 50] * 2)
        with patch.object(merge, 'call_merge', side_effect=[RuntimeError('finish_reason=length'), 'ok']) as call:
            text = merge_chain(obj, pair, 'latest')
            skipped = merge_chain(obj, text, 'next')
            self.assertTrue(skipped.startswith(text + SEPARATOR))
            call.assert_called_once()
            self.assertEqual(merge.parse_chain(merge_chain(obj, skipped, 'end'))[1], (1, 'ok'))

    def test_pair_error_backs_off_only_on_own_engine(self):
        previous = SEPARATOR.join(['anchor'] + ['history ' * 50] * 2)
        obj = engine(100)
        with patch.object(merge, 'call_merge', side_effect=[RuntimeError('offline'), 'ok']) as call:
            text = merge_chain(obj, previous, 'latest')
            self.assertTrue(merge_chain(obj, text, 'next').startswith(text + SEPARATOR))
            call.assert_called_once()
            self.assertEqual(merge.parse_chain(merge_chain(engine(100), text, 'next'))[1], (1, 'ok'))

    def test_no_retry_for_other_failures(self):
        previous = SEPARATOR.join(['anchor'] + ['history ' * 50] * 4)
        appended = merge_chain(engine(), previous, 'latest')
        for failure in (TimeoutError(), RuntimeError(), ' '):
            with self.subTest(failure=type(failure)), patch.object(
                merge, 'call_merge', side_effect=[failure]
            ) as call:
                self.assertEqual(merge_chain(engine(100), previous, 'latest'), appended)
                call.assert_called_once()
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
                return 'short' if clock.monotonic.return_value > 100 else 'long ' * 500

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