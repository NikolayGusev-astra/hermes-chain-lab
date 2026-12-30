"""Offline wire checks through Hermes and the explicit prefix adapter."""
import json
from time import monotonic
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI
from agent import auxiliary_client as aux
from chain_lab.deadline import call_merge
from chain_lab.engine import ChainLab

URL = 'https://example.net:8088/v1'
MODEL = 'DeepSeek-V4.1-Flash-1017-oQ4-mtp'


class ThinkingTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict('os.environ', CHAIN_LAB_THINKING_BASE_URL=URL)
        env.start()
        self.addCleanup(env.stop)
        self.calls = []
        self.client = self.make_client(URL)
        self.engine = ChainLab(model=MODEL, quiet_mode=True, config_context_length=128000, protect_last_n=2)
        self.engine.on_session_start('session')
        self.messages = [{'role': 'user', 'content': 'history'}]

    def make_client(self, url):
        def record(request):
            body = json.loads(request.content)
            self.calls.append(body)
            if getattr(self, 'reject_first', False) and len(self.calls) == 1:
                return httpx.Response(400, json={'error': {'message': 'bad input'}})
            message = {'role': 'assistant', 'content': 'Historical checkpoint. ' * 30}
            choice = {'index': 0, 'finish_reason': 'stop', 'message': message}
            if body.get('stream'):
                choice['delta'] = choice.pop('message')
                chunk = json.dumps({'choices': [choice], 'model': MODEL})
                return httpx.Response(200, text=f'data: {chunk}\n\ndata: [DONE]\n\n',
                                      headers={'content-type': 'text/event-stream'})
            return httpx.Response(200, json={'choices': [choice], 'model': MODEL})
        client = OpenAI(api_key='fixture', base_url=url, max_retries=0,
                        http_client=httpx.Client(transport=httpx.MockTransport(record)))
        self.addCleanup(client.close)
        return client

    def test_payload(self):
        from chain_lab.thinking import compaction_payload
        original = {'enable_thinking': True, 'seed': 4}
        self.assertEqual(compaction_payload(original, False), {'enable_thinking': False, 'seed': 4})
        self.assertEqual(original, {'enable_thinking': True, 'seed': 4})
        self.assertIsNot(compaction_payload(original, None), original)
        self.assertEqual(compaction_payload(original, None), original)

    def test_prefix_and_reroute(self):
        other = self.make_client('https://example.net.example:8088/v1')
        rows = [{'role': ('user', 'assistant')[i % 2], 'content': str(i) + ' abc' * 500}
                for i in range(59)]
        wire = [{'role': 'system', 'content': 'original'}] + rows

        def dispatch(create, messages, **kwargs):
            create(self.client, model=MODEL, messages=messages)
            create(other, model=MODEL, messages=messages)
            return create(self.client, model='other', messages=messages)

        with self.engine.lab_runtime(dispatch) as lab:
            lab.main(self.client, model=MODEL, messages=wire)
            self.engine.compress(rows, force=True, fresh_summary=True)
        main, prefix, foreign, different_model = self.calls
        self.assertEqual(prefix['messages'][0], wire[0])
        self.assertIs(prefix['enable_thinking'], False)
        for body in (main, foreign, different_model):
            self.assertNotIn('enable_thinking', body)
        self.assertEqual(self.engine.prefix_status, 'standard')

    def test_native_recovery_rechecks_each_destination(self):
        self.reject_first = True
        other = self.make_client('https://other.invalid/v1')
        route = (self.client, MODEL, 'example', 'example')
        request = {'model': MODEL, 'messages': self.messages}

        def ladder(*args, **kwargs):
            yield aux._LadderStep('call', (self.client, request))
            yield aux._LadderStep('retry_same_provider', ('example', MODEL, ()))
            yield aux._LadderStep('fallback', (other, MODEL, 'other'))
            return (yield aux._LadderStep('fallback', (self.client, MODEL, 'example')))

        def destination(client, model, label, **kwargs):
            dest = aux._FallbackDestination(label, str(client.base_url), 'chat_completions', model)
            return dest, request, None

        with (
            patch.object(aux, '_resolve_call_client', return_value=route),
            patch.object(aux, '_start_recovery_ladder', ladder),
            patch.object(aux, '_prepare_same_provider_retry', return_value=(self.client, request, 'example')),
            patch.object(aux, '_plan_fallback_candidate', destination),
        ):
            self.engine._summary_call_llm()(task='compression', messages=self.messages)
        self.assertEqual([p.get('enable_thinking') for p in self.calls], [False, False, False, None, False])
        self.assertNotIn('extra_body', request)

    def test_native_summary_merge_and_inheritance(self):
        route = (self.client, MODEL, 'example', 'example')
        with patch.object(aux, '_resolve_call_client', return_value=route), \
             patch.object(aux, '_get_task_extra_body', side_effect=lambda task: {'seed': 4}):
            self.engine._call_summary_llm(self.messages, monotonic())
            self.engine.chain_compaction_thinking = True
            now = monotonic()
            call_merge(self.engine, self.messages, now, frozenset(), now + 5)
            self.engine.chain_compaction_thinking = None
            self.engine._call_summary_llm(self.messages, monotonic())
            aux.call_llm(task='compression', messages=self.messages)
        self.assertEqual([p.get('enable_thinking') for p in self.calls], [False, True, None, None])
        self.assertEqual([p['seed'] for p in self.calls], [4] * 4)
