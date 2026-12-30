"""Explicit synchronous Chat adapter, one fresh engine per lab session.

After session start: with engine.lab_runtime(dispatch) as lab:
    response = lab.main(client, **chat_kwargs)
    result = engine.compress(history, force=True, fresh_summary=True)

Trusted dispatch(create, **summary_kwargs) owns routing and data-use checks.
It must call create(resolved_client, **final_chat_kwargs) inline. No automatic
CLI/gateway interception, streaming, or concurrent use of the same engine.
"""
from .bridge import observe_chat, prefix_request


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
        try:
            return client.chat.completions.create(**request)
        except BaseException:
            self.context_compressor._sent = None
            raise

    def send(self, **kwargs):
        self._check()
        # The lab supplies its own resolved client, not credentials from Hermes.
        kwargs.pop('api_key', None)
        if kwargs.get('main_runtime'):
            kwargs['main_runtime'] = {k: v for k, v in kwargs['main_runtime'].items() if k != 'api_key'}
        active = True

        def create(client, **request):
            self._check()
            if not active:
                raise RuntimeError('expired chain_lab dispatch')
            payload = prefix_request(self.context_compressor, client, request)
            return client.chat.completions.create(**payload)

        try:
            response = self._dispatch(create, **kwargs)
            self._check()
            return response
        finally:
            active = False
