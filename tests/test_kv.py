import unittest
from benchmarks.kv import metrics, report


class KVTest(unittest.TestCase):
    def test_weighted(self):
        data = metrics([dict(prompt=90, cached=90), dict(prompt=10, cached=0)])
        self.assertEqual((data['reuse_pct'], data['fresh']), (90, 10))

    def test_unknown(self):
        data = metrics([dict(prompt=10, cached=None), dict(prompt=10, cached=3)])
        self.assertEqual(data['known'], 1)
        self.assertIsNone(data['fresh'])
        self.assertIsNone(data['reuse_pct'])
        self.assertIsNone(metrics([])['reuse_pct'])

    def test_missing_dispatch(self):
        event = dict(uid='a', arm='oldest', n=1, stage='main', prompt=10, cached=4)
        missing = dict(uid='b', arm='oldest', n=1, stage='merge')
        result = report([event], [event, missing])['oldest']
        self.assertEqual(result['work']['missing_responses'], 1)
        self.assertEqual(result['work']['fresh'], 6)
        self.assertIsNone(result['work']['fresh_per_round'])
        self.assertEqual(result['merge']['missing_responses'], 1)

    def test_invalid(self):
        for value in (True, -1, 11):
            with self.assertRaises(ValueError):
                metrics([dict(prompt=10, cached=value)])

    def test_retries_and_quiz(self):
        events = [dict(arm='oldest', n=1, uid=str(i), stage=stage, prompt=10, cached=4)
                  for i, stage in enumerate(['main','tool','summary','merge','merge','quiz'])]
        rows = report(events)['oldest']
        self.assertEqual(rows['work']['fresh_per_round'], 30)
        self.assertEqual(rows['all']['fresh'], 36)
        with self.assertRaises(ValueError):
            report(events + events)
