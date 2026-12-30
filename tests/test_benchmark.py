import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from benchmarks import run


class BenchmarkTests(unittest.TestCase):
    def test_sequential_offline(self):
        output = io.StringIO()
        with patch('socket.socket.connect', side_effect=AssertionError) as connect, redirect_stdout(output):
            run.main(['--strategy', 'sequential'])
        connect.assert_not_called()
        data = json.loads(output.getvalue())
        self.assertEqual(data['mode'], 'structural')
        row, = data['results']
        self.assertEqual(row['calls'], 49)
        self.assertEqual(row['retained'], 250)
        self.assertEqual(row['depth_by_fact'], [d for d in [49, *range(49, 0, -1)] for _ in range(5)])

    def test_checkout_with_real_engine(self):
        import chain_lab
        strategy = '2048' if hasattr(chain_lab.merge, 'parse_chain') else 'v0.1.0'
        row = run.benchmark(strategy, chain_lab, run.structural, *run.corpus())
        self.assertEqual(row['retained'], 250)
        self.assertGreater(row['merges'], 0)
        self.assertEqual(len(row['depth_by_fact']), 250)
        self.assertEqual(row['depth_by_fact'][-5:], [0] * 5)
        if strategy == '2048':
            self.assertEqual(row['depth_by_fact'][:5], [0] * 5)
            self.assertLessEqual(row['merges'], row['calls'])
            self.assertEqual(row['stale'], sorted(run.STALE))
        else:
            self.assertEqual(row['depth_by_fact'][0], row['merges'])

    def test_groups_and_retries(self):
        import chain_lab
        leaf = (0, 'raw', (), 1)
        triple = (1, 'three', ('a', 'b', 'c'), 3)
        pair = (1, 'two', ('d', 'e'), 2)
        states = [[leaf] * n for n in (2, 3, 4)] + [
            [leaf, triple, leaf], [leaf, triple, leaf, leaf],
            [leaf, triple, pair, leaf], [leaf, (2, 'five', ('x', 'y'), 5), leaf, leaf]]

        def append(engine, previous, latest):
            for _ in range({5: 2, 7: 1, 8: 1}.get(int(latest), 0)):
                engine._call_summary_llm([])
            return latest

        with patch.object(chain_lab.merge, 'merge_chain', append), patch.object(
                chain_lab.merge, 'parse_lineage', side_effect=states, create=True):
            row = run.benchmark('2048', chain_lab, lambda _: 'ok', list('12345678'), [])
        self.assertEqual((row['calls'], row['merges'], row['blocks']), (4, 3, 4))
        self.assertEqual(row['depth_by_fact'], [0]*5 + [2]*25 + [0]*10)
        self.assertEqual((row['max_depth'], row['mean_depth']), (2, 1.25))

    def test_stale_is_separate_from_wrong_or_missing(self):
        summaries, facts = run.corpus()
        self.assertIn('F101=0000', summaries[1])
        result = run.score(f'{facts[100]} F101=0000 F101=0000 F999=abcd', facts)
        self.assertEqual(result['retained'], 1)
        self.assertEqual(result['stale'], ['F101=0000'])
        self.assertEqual(result['unexpected'], ['F999=abcd'])
        self.assertEqual(run.score(' '.join(facts), facts)['stale'], [])

    def test_nearest_rank(self):
        self.assertEqual(run.timings(list(range(20, 0, -1))), {'p50': 10, 'p95': 19, 'sum': 210})

    def test_wrong_value_duplicate_and_substring(self):
        self.assertEqual(run.score('F001=aaaa F001=aaaa F002=cccc F003=dddd0',
                                   ['F001=aaaa', 'F002=bbbb', 'F003=dddd'])['retained'], 1)

    def test_live_requires_configuration(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run.main(['--live'])

    def test_live_payload(self):
        with patch('benchmarks.run.HTTPSConnection') as conn:
            client = conn.return_value
            response = client.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}'
            complete = run.live_client('https://example.invalid/v1', 'test')
            self.assertEqual(complete([]), 'ok')
            method, path, body, headers = client.request.call_args.args
            self.assertEqual((method, path), ('POST', '/v1/chat/completions'))
            self.assertEqual(json.loads(body), {'model': 'test', 'messages': [], 'temperature': 0})
            response.status = 500
            with self.assertRaises(RuntimeError):
                complete([])