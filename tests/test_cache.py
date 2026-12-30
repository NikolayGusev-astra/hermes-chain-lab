"""Offline Chat boundary checks using the real compressor and a recording client."""
from contextvars import copy_context
from copy import deepcopy
from types import SimpleNamespace
import unittest

from chain_lab.engine import ChainLab
from chain_lab.bridge import prefix_attempt, prefix_request


class Client:
    base_url = 'https://example.invalid/v1/'
    api_key = 'fixture'
    default_headers = {}

    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.calls = []
        self.usage = {'prompt_tokens': 200, 'prompt_tokens_details': {'cached_tokens': 0}}

    def create(self, **kw):
        self.calls.append(kw)
        message = SimpleNamespace(content='Historical checkpoint. ' * 30)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')], usage=self.usage)


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.engine = ChainLab(model='test', quiet_mode=True, config_context_length=128000, protect_last_n=2)
        self.engine.on_session_start('session')
        self.client = Client()
        self.rows = [{'role': ('user', 'assistant')[i % 2], 'content': str(i) + ' abc' * 500}
                     for i in range(59)]
        self.wire = [{'role': 'system', 'content': 'system'}] + deepcopy(self.rows)

    def dispatch(self, create, messages, **kwargs):
        return create(self.client, model='test', messages=messages)

    def compress(self, dispatch=None, **options):
        with self.engine.lab_runtime(dispatch or self.dispatch) as lab:
            lab.main(self.client, messages=self.wire, model='test', **options)
            self.engine.compress(self.rows, force=True, fresh_summary=True)
        self.assertGreaterEqual(len(self.client.calls), 2)
        return self.client.calls[-1]

    def test_exact_prefix_and_zero_usage(self):
        end = self.engine._plan_compaction_window(self.rows)[3]
        payload = self.compress(prompt_cache_key='session')
        self.assertEqual(payload['messages'][:-1], self.wire[:end + 1])
        self.assertIn('Historical checkpoint only', payload['messages'][-1]['content'])
        self.assertEqual(payload['prompt_cache_key'], 'session')
        self.assertEqual(self.engine.prefix_usage, {'prompt_tokens': 200, 'cached_tokens': 0})

    def test_changed_history(self):
        self.rows[1]['content'] = 'edited'
        self.assertNotEqual(self.compress()['messages'][0], self.wire[0])

    def test_changed_tail_of_observed_history(self):
        self.rows[-1]['content'] = 'different branch'
        self.assertNotEqual(self.compress()['messages'][0], self.wire[0])

    def test_unsupported_transport(self):
        for options in ({'stream': True}, {'extra_body': {'route': 'other'}}, {'service_tier': 'priority'}):
            with self.subTest(options=options):
                self.assertNotEqual(self.compress(**options)['messages'][0], self.wire[0])

    def test_changed_dispatch_messages(self):
        def dispatch(create, messages, **kwargs):
            messages[-1]['content'] = 'different instruction'
            return create(self.client, model='test', messages=messages)
        self.assertEqual(self.compress(dispatch)['messages'][-1]['content'], 'different instruction')

    def test_retry_uses_final_route_only(self):
        def dispatch(create, messages, **kwargs):
            create(self.client, model='test', messages=messages)
            self.client.calls[-1]['messages'][0]['content'] = 'mutated'
            create(self.client, model='test', messages=messages)
            self.client.default_query = {'tenant': 'other'}
            return create(self.client, model='test', messages=messages)
        payload = self.compress(dispatch)
        self.assertEqual(self.client.calls[2]['messages'][0], self.wire[0])
        self.assertNotEqual(payload['messages'][0], self.wire[0])
        self.assertEqual(self.engine.prefix_status, 'standard')
        self.assertIsNone(self.engine.prefix_usage)

    def test_model_fallback_cannot_inherit_usage(self):
        def dispatch(create, messages, **kwargs):
            create(self.client, model='test', messages=messages)
            return create(self.client, model='other', messages=messages)
        self.assertNotEqual(self.compress(dispatch)['messages'][0], self.wire[0])
        self.assertIsNone(self.engine.prefix_usage)

    def test_noop_does_not_repeat_metrics(self):
        self.compress()
        self.engine.compress([], force=True)
        self.assertIsNone(self.engine.prefix_usage)
        self.assertNotEqual(self.engine.prefix_status, 'prefix-requested')

    def test_invalid_usage(self):
        self.client.usage = {'prompt_tokens': 'unknown', 'cached_tokens': 1}
        self.compress()
        self.assertEqual(self.engine.prefix_usage, {'prompt_tokens': None, 'cached_tokens': None})

    def test_rotation_requires_matching_parent(self):
        self.engine._previous_summary = 'old context'
        with self.engine.lab_runtime(self.dispatch) as lab:
            self.engine.on_session_start('new', boundary_reason='compression', old_session_id='unrelated')
            with self.assertRaises(RuntimeError):
                lab.main(self.client, messages=self.wire, model='test')
        self.assertIsNone(self.engine._previous_summary)
        self.assertFalse(self.client.calls)

    def test_owner_and_nested_attempt_isolation(self):
        request = {'model': 'test', 'messages': []}
        def hook(scope, fields):
            return {'messages': self.wire}
        with prefix_attempt(hook, self.engine):
            self.assertIs(prefix_request(object(), self.client, request), request)
            with prefix_attempt(None):
                self.assertIs(prefix_request(self.engine, self.client, request), request)
            self.assertEqual(prefix_request(self.engine, self.client, request)['messages'], self.wire)
        self.assertIs(prefix_request(self.engine, self.client, request), request)
    def test_expired_attempt_in_copied_context(self):
        request = {'model': 'test', 'messages': []}
        with prefix_attempt(lambda *_: {'messages': self.wire}, self.engine):
            copied = copy_context()
        self.assertIs(copied.run(prefix_request, self.engine, self.client, request), request)

    def test_nonprefix_merge_does_not_overwrite_summary_metrics(self):
        with self.engine.lab_runtime(self.dispatch) as lab:
            lab.main(self.client, messages=self.wire, model='test')
            self.engine.compress(self.rows, force=True, fresh_summary=True)
            self.assertEqual(self.engine.prefix_status, 'prefix-requested')
            with prefix_attempt(None):
                self.client.usage = {'prompt_tokens': 999}
                self.engine._summary_call_llm()(messages=[{'role': 'user', 'content': 'merge'}])
            self.assertEqual(self.engine.prefix_usage, {'prompt_tokens': 200, 'cached_tokens': 0})

    def test_historical_tool_exchange(self):
        tools = [{'type': 'function', 'function': {'name': 'check'}}]
        call = {'id': 'a', 'type': 'function', 'function': {'name': 'check', 'arguments': '{}'}}
        self.rows[5:7] = [{'role': 'assistant', 'tool_calls': [call]},
                          {'role': 'tool', 'tool_call_id': 'a', 'content': 'done'}]
        self.wire[6:8] = deepcopy(self.rows[5:7])
        payload = self.compress(tools=tools, tool_choice='auto')
        self.assertEqual(payload['tool_choice'], 'none')
        self.assertEqual(payload['tools'], tools)
        self.assertEqual(payload['messages'][6:8], self.rows[5:7])
        self.wire[7]['tool_call_id'] = 'mismatch'
        self.assertNotIn('tools', self.compress(tools=tools))

    def test_route_mismatch(self):
        for field, value in [('api_key', 'other'), ('project', 'other'), ('default_headers', {'tenant': 'other'}),
                             ('base_url', 'https://other.invalid/v1/')]:
            with self.subTest(field=field):
                other = Client()
                setattr(other, field, value)

                def dispatch(create, messages, **kwargs):
                    return create(other, model='test', messages=messages)

                with self.engine.lab_runtime(dispatch) as lab:
                    lab.main(self.client, messages=self.wire, model='test')
                    self.engine.compress(self.rows, force=True, fresh_summary=True)
                self.assertNotEqual(other.calls[-1]['messages'][0], self.wire[0])
                self.assertIsNone(self.engine.prefix_usage)
    def test_different_transport_with_same_route(self):
        class OtherClient(Client):
            pass

        other = OtherClient()

        def dispatch(create, messages, **kwargs):
            return create(other, model='test', messages=messages)

        with self.engine.lab_runtime(dispatch) as lab:
            lab.main(self.client, messages=self.wire, model='test')
            self.engine.compress(self.rows, force=True, fresh_summary=True)
        self.assertNotEqual(other.calls[-1]['messages'][0], self.wire[0])

    def test_valid_rotation_preserves_handoff_only(self):
        self.engine._previous_summary = 'old context'
        self.engine.on_session_start('new', boundary_reason='compression', old_session_id='session')
        self.assertEqual(self.engine._previous_summary, 'old context')
        self.assertIsNone(self.engine._sent)
    def test_prefix_delivery_failure_never_replays_flattened(self):
        class Disconnect(Client):
            def create(self, **kw):
                self.calls.append(kw)
                if len(self.calls) == 2:
                    raise ConnectionError('connection reset')
                return Client().create(**kw)

        self.client = Disconnect()
        self.engine.summary_model = 'distinct-aux'
        dispatches = []

        def dispatch(create, messages, **kwargs):
            dispatches.append(1)
            try:
                return create(self.client, model='test', messages=messages)
            except ConnectionError:
                return create(self.client, model='other', messages=messages)

        with self.engine.lab_runtime(dispatch) as lab:
            lab.main(self.client, messages=self.wire, model='test')
            result = self.engine.compress(self.rows, force=True, fresh_summary=True)
        self.assertEqual(self.client.calls[1]['messages'][0], self.wire[0])
        self.assertEqual(len(self.client.calls), 2)
        self.assertEqual(len(dispatches), 1)
        self.assertEqual(result, self.rows)
        self.assertIsNone(self.engine.prefix_usage)

    def test_snapshot_only_after_main_and_until_checkpoint(self):
        engine = self.engine
        class Observed(Client):
            def create(self, **kw):
                self.pending = engine._sent is not None
                return super().create(**kw)

        client = Observed()
        with engine.lab_runtime(self.dispatch) as lab:
            lab.main(client, messages=self.wire, model='test')
            self.assertFalse(client.pending)
            self.assertIsNotNone(engine._sent)
            engine._previous_summary = 'old checkpoint'
            engine._record_summary_success('new checkpoint')
            self.assertIn('new checkpoint', engine._previous_summary)
            self.assertIsNone(engine._sent)
            lab.main(client, messages=self.wire, model='test')
            self.assertIsNotNone(engine._sent)
    def test_disconnect_propagated_by_dispatch_does_not_trigger_core_retry(self):
        def dispatch(create, messages, **kwargs):
            create(self.client, model='test', messages=messages)
            raise TimeoutError('no acknowledgement')

        self.engine.summary_model = 'distinct-aux'
        self.compress(dispatch)
        self.assertEqual(len(self.client.calls), 2)
        self.assertTrue(self.engine._last_compress_aborted)
        self.assertIsNone(self.engine.prefix_usage)
