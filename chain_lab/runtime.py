"""Explicit synchronous Chat adapter, one fresh engine per lab session.

After session start: with engine.lab_runtime(dispatch) as lab:
    response = lab.main(client, **chat_kwargs)
    result = engine.compress(history, force=True, fresh_summary=True)

Trusted dispatch(create, **summary_kwargs) owns routing and data-use checks.
It must call create(resolved_client, **final_chat_kwargs) inline. No automatic
CLI/gateway interception, streaming, or concurrent use of the same engine.
"""
from copy import deepcopy

from .thinking import chat_request
from .bridge import observe_chat, prefix_active, prefix_request


class RuntimeAdapter:
    def __init__(self, engine, dispatch):
        self.context_compressor = engine
        self._dispatch = dispatch
        self._session = engine._session_id

    def _check(self):
        if self.context_compressor._lab is not self or self.context_compressor._session_id != self._session:
            raise RuntimeError('expired chain_lab session')

    def main(self, client, **request):
        self._check()
        observe_chat(self, client, request)
        engine = self.context_compressor
        snapshot, engine._sent = engine._sent, None
        response = client.chat.completions.create(**request)
        self._check()
        if response is not None:
            engine._sent = snapshot
        return response

    def send(self, **kwargs):
        self._check()
        # The lab supplies its own resolved client, not credentials from Hermes.
        kwargs.pop('api_key', None)
        if kwargs.get('main_runtime'):
            kwargs['main_runtime'] = {k: v for k, v in kwargs['main_runtime'].items() if k != 'api_key'}
        active = True
        engine = self.context_compressor
        original = deepcopy(kwargs.get('messages')) if prefix_active(engine) else None
        prefixed_response = None
        delivery_failed = False

        def create(client, **request):
            nonlocal prefixed_response, delivery_failed
            self._check()
            if not active:
                raise RuntimeError('expired chain_lab dispatch')
            if delivery_failed:
                raise RuntimeError('prefix delivery uncertain; refusing replay')
            prefixed_response = None
            payload = request
            if original is not None and request.get('messages') == original:
                payload = prefix_request(engine, client, request)
            # A disconnect does not prove that the server rejected the request.
            delivery_failed = payload is not request
            request_kwargs = chat_request(client, payload, engine.chain_compaction_thinking)
            response = client.chat.completions.create(**request_kwargs)
            delivery_failed = False
            if payload is not request:
                prefixed_response = response
            return response

        try:
            response = self._dispatch(create, **kwargs)
            self._check()
            if delivery_failed:
                raise RuntimeError('prefix delivery uncertain')
            # Never attribute an alternate route's usage to an earlier try.
            if original is not None and response is not prefixed_response:
                engine.prefix_status = 'standard'
                engine.prefix_usage = None
            return response
        finally:
            active = False
            original = prefixed_response = None