"""Exercise the installed plugin across interpreter restarts, offline."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from threading import Event
from unittest.mock import patch


class HandoffTest(unittest.TestCase):
    def test_restart_and_prepared_replay(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as home:
            profile = Path(home) / '.hermes'
            shutil.copytree(root / 'chain_lab', profile / 'plugins' / 'chain_lab')
            env = dict(HOME=home, HERMES_HOME=str(profile), PATH=os.environ['PATH'],
                       PYTHONPATH=os.pathsep.join(map(os.path.abspath, sys.path)))
            history = '[]'
            for step in (1, 2):
                result = subprocess.run([sys.executable, '-B', __file__, str(step)],
                                        cwd=home, env=env, input=history, text=True,
                                        capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                history = result.stdout


def exercise(step, rows):
    from agent.auxiliary_client import AuxiliaryExplicitCancellation, aux_interrupt_protection
    from plugins.context_engine import load_context_engine
    from agent.compaction.prepared_compaction import PreparedSummary
    from chain_lab.merge import SEPARATOR, parse_chain
    from test_cache import Client

    check = unittest.TestCase()

    def load():
        engine = load_context_engine('chain_lab')
        check.assertEqual(engine.name, 'chain_lab')
        engine.context_length = 128000
        engine.protect_last_n = 2
        engine.on_session_start('session')
        return engine

    engine = load()
    rows.extend({'role': ('user', 'assistant')[i % 2], 'content': f'{step}:{i}' + ' abc' * 500}
                for i in range(len(rows) % 2, 59))
    client = Client()

    def dispatch(create, messages, **kwargs):
        return create(client, model='test', messages=messages)

    cancelled = Event()

    def cancel_after_reply(*args, **kwargs):
        reply = dispatch(*args, **kwargs)
        cancelled.set()
        return reply

    _, _, start, end = engine._plan_compaction_window(rows)
    wire = [{'role': 'system', 'content': 'system'}] + rows
    with engine.lab_runtime(cancel_after_reply) as lab, aux_interrupt_protection(cancel_event=cancelled):
        lab.main(client, model='test', messages=wire)
        with check.assertRaises(AuxiliaryExplicitCancellation):
            engine.compress(rows, force=True, fresh_summary=True)
        check.assertTrue(cancelled.is_set())
        check.assertIsNone(engine._previous_summary)
        check.assertIsNone(engine._sent)
    client.calls.clear()
    with engine.lab_runtime(dispatch) as lab:
        lab.main(client, model='test', messages=wire)
        compressed = engine.compress(rows, force=True, fresh_summary=True)
        check.assertIsNone(engine._sent)
    check.assertEqual(len(client.calls), 2)
    if step == 1:
        check.assertEqual(client.calls[1]['messages'][:-1], wire[:end + 1])
        check.assertEqual(engine.prefix_usage['cached_tokens'], 0)
    body = engine._previous_summary
    check.assertEqual(len(parse_chain(body)), step)
    if step == 2:
        previous = body.rsplit(SEPARATOR, 1)[0]
        check.assertTrue(any(previous in row['content'] for row in rows))
        check.assertIn(parse_chain(previous)[-1][1], client.calls[1]['messages'][-1]['content'])
        check.assertIsNone(engine.prefix_usage)
    check.assertEqual(sum(body in row['content'] for row in compressed), 1)

    # A prepared pass already contains the full chain, not a new leaf.
    replay = load()
    entry = PreparedSummary('session', start, end, (), engine._with_summary_prefix(body), body)
    with patch.object(replay, '_take_prepared_summary', return_value=entry):
        adopted = replay.compress(rows, force=True)
    check.assertEqual(replay._previous_summary, body)
    check.assertEqual(adopted, compressed)
    return compressed


if __name__ == '__main__':
    with patch.object(socket.socket, 'connect', side_effect=AssertionError('offline')):
        json.dump(exercise(int(sys.argv[1]), json.load(sys.stdin)), sys.stdout)
