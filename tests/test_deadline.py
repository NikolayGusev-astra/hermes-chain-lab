import threading
import time
import unittest
from contextvars import ContextVar
from unittest.mock import patch

from agent import auxiliary_client as aux
from chain_lab import bridge, deadline
from chain_lab.engine import ChainLab


class DeadlineTests(unittest.TestCase):
    def setUp(self):
        self.engine = ChainLab(model='', quiet_mode=True)
        self.engine._previous_summary = 'old'
        self.engine._active_compression_telemetry = {'original': True}
        self.messages = [{'role': 'user', 'content': 'pair'}]
        self.policy = frozenset({'restricted'})

    def call(self, budget=2):
        start = time.monotonic()
        return deadline.call_merge(self.engine, self.messages, start, self.policy, start + budget)

    def test_scoped_policy_and_prefix(self):
        session = ContextVar('session')
        self.engine.prefix_status = 'prefix-requested'

        def respond(worker, messages, started, policy):
            self.assertIsNot(worker, self.engine)
            self.assertEqual(worker.prefix_status, 'standard')
            self.assertEqual(tuple(bridge._hook.get()), (None, None))
            self.assertEqual(policy, self.policy)
            self.assertEqual(session.get(), 'current')
            session.set('private')
            self.assertGreater(aux._current_aux_stream_deadline(), started)
            return 'merged'

        token = session.set('current')
        try:
            with bridge.prefix_attempt(respond, self.engine), patch.object(ChainLab, '_call_summary_llm', respond):
                self.assertEqual(self.call(), 'merged')
                self.assertEqual(tuple(bridge._hook.get()), (self.engine, respond))
                self.assertEqual(session.get(), 'current')
                self.assertEqual(self.engine.prefix_status, 'prefix-requested')
        finally:
            session.reset(token)

    def test_real_summary_preserves_host_limit_and_policy(self):
        from types import SimpleNamespace

        limit = time.monotonic() + 1

        def dispatch(create, **kwargs):
            self.assertEqual(kwargs['data_use'], self.policy)
            self.assertEqual(aux._current_aux_stream_deadline(), limit)
            message = SimpleNamespace(content='merged')
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')])

        with self.engine.lab_runtime(dispatch), aux.aux_stream_deadline(lambda: limit):
            self.assertEqual(self.call(), 'merged')

    def test_expired_never_dispatches(self):
        with patch.object(ChainLab, '_call_summary_llm') as call:
            with self.assertRaises(TimeoutError):
                self.call(0)
            call.assert_not_called()

    def test_provider_errors_propagate(self):
        for error in (ValueError('bad response'), aux.AuxiliaryExplicitCancellation()):
            with patch.object(ChainLab, '_call_summary_llm', side_effect=error):
                with self.assertRaises(type(error)) as raised:
                    self.call()
                self.assertIs(raised.exception, error)

    def test_timeout_keeps_slot_until_worker_exits(self):
        release = threading.Event()
        workers = []
        cancelled = threading.Event()

        def slow(worker, messages, *args):
            workers.append(threading.current_thread())
            release.wait(3)
            if aux._aux_interrupt_cancel_requested():
                cancelled.set()
            messages[0]['content'] = 'modified'
            worker._previous_summary = 'late'
            if worker._active_compression_telemetry is not None:
                worker._active_compression_telemetry.clear()
            return 'late'

        with patch.object(deadline, '_slots', threading.BoundedSemaphore(1)):
            try:
                with patch.object(ChainLab, '_call_summary_llm', slow):
                    start = time.monotonic()
                    with self.assertRaises(TimeoutError):
                        self.call(0.1)
                    self.assertLess(time.monotonic() - start, 1)
                    with self.assertRaises(TimeoutError):
                        self.call(0.1)
                    self.assertEqual(len(workers), 1)
                    self.assertTrue(workers[0].is_alive())
            finally:
                release.set()
                for worker in workers:
                    worker.join(1)
            self.assertTrue(cancelled.is_set())
            self.assertEqual(self.engine._previous_summary, 'old')
            self.assertEqual(self.engine._active_compression_telemetry, {'original': True})
            self.assertEqual(self.messages[0]['content'], 'pair')
            with patch.object(ChainLab, '_call_summary_llm', return_value='fresh'):
                self.assertEqual(self.call(), 'fresh')

    def test_host_cancel_during_blocked_call(self):
        stop = threading.Event()
        release = threading.Event()
        workers = []

        def blocked(*args):
            workers.append(threading.current_thread())
            stop.set()
            release.wait(3)
            return 'discard'

        with aux.aux_interrupt_protection(cancel_event=stop), patch.object(ChainLab, '_call_summary_llm', blocked):
            try:
                start = time.monotonic()
                with self.assertRaises(aux.AuxiliaryExplicitCancellation):
                    self.call()
                self.assertLess(time.monotonic() - start, 1)
                self.assertTrue(workers[0].is_alive())
            finally:
                release.set()
                for worker in workers:
                    worker.join(1)

    def test_fence_wins_over_ready_result(self):
        stop = threading.Event()
        self.engine._compression_cancelled_check = stop.is_set

        def respond(*args):
            stop.set()
            return 'discard'

        with patch.object(ChainLab, '_call_summary_llm', respond):
            with self.assertRaises(aux.AuxiliaryExplicitCancellation):
                self.call()
