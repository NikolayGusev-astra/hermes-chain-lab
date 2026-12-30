import unittest
from unittest.mock import MagicMock
from benchmarks.prefix_probe import measure, fixture, replay


class PrefixProbe(unittest.TestCase):
    def test_isolated_decision(self):
        a, b = [fixture(p, 32, 1) for p in ('oldest', 'cache_aware')]
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[2], (0, 2, 2, 0, 0, 0))
        self.assertEqual(b[2], (0, 1, 1, 2, 1, 0))

    def test_no_extra_merges_in_reference_corpus(self):
        a, b = [replay(p) for p in ('oldest', 'cache_aware')]
        self.assertEqual(b['retained'], 250)
        self.assertLessEqual(len(b['merges']), len(a['merges']))

    def test_role_chunk_and_unknown_usage(self):
        client = MagicMock()
        resp = client.stream.return_value.__enter__.return_value
        resp.iter_lines.return_value = [
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            'data: {"choices":[{"delta":{"content":"42"},"finish_reason":"stop"}]}',
            'data: {"usage":{"prompt_tokens":12}}', 'data: [DONE]']
        row = measure(client, 'test', 'unique', [])
        self.assertEqual(row['answer'], '42')
        self.assertTrue(row['done'])
        self.assertIsNone(row['cached'])
