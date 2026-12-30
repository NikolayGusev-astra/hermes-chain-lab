"""Per-call MiniMux policy. Never add transport options to shared fallback kwargs."""
import os
from pathlib import Path
from types import FunctionType


def thinking_url():
    url = os.getenv('CHAIN_LAB_THINKING_BASE_URL')
    if url is None:
        home = Path(os.getenv('HERMES_HOME') or Path.home() / '.hermes')
        try:
            url = (home / 'chain_lab_thinking_url').read_text(encoding='utf-8')
        except (OSError, UnicodeError):
            return ''
    return url.strip().rstrip('/')


def compaction_payload(payload: dict, enabled: bool | None) -> dict:
    """Copy a compatible JSON body (or SDK extra_body); None preserves inheritance."""
    result = dict(payload)
    if enabled is not None:
        if type(enabled) is not bool:
            raise TypeError('chain_compaction_thinking must be bool or None')
        result['enable_thinking'] = enabled
    return result


def chat_request(client, request, enabled):
    url = str(getattr(client, 'base_url', '')).rstrip('/')
    model = request.get('model')
    if (enabled is None or not url or url != thinking_url()
            or not isinstance(model, str) or not model.lower().startswith('deepseek-')):
        return request
    body = compaction_payload(request.get('extra_body') or {}, enabled)
    return {**request, 'extra_body': body}


def summary_transport(call, enabled):
    """Bind only Hermes' sync compression dispatch, including recovery rungs.

    Hermes 35ff9ca8ce7 forwards call_llm(extra_body=...) across providers and
    has no writable per-attempt hook. Give the four dispatch functions private
    dependency dictionaries instead. No assignment to Hermes modules, shared
    clients or function globals. Keep its relay scope, limits and retry logic.
    """
    from agent import auxiliary_client as aux
    from openai import OpenAI

    if enabled is None or not thinking_url() or call is not aux.call_llm or not hasattr(call, '__wrapped__'):
        return call

    def completion(client, kwargs, **options):
        if isinstance(client, OpenAI) and options.get('api_mode') in (None, '', 'chat_completions'):
            kwargs = chat_request(client, kwargs, enabled)
        return aux._relay_sync_completion(client, kwargs, **options)

    def bind(fn, **dependencies):
        local = FunctionType(fn.__code__, {**vars(aux), **dependencies}, fn.__name__,
                             fn.__defaults__, fn.__closure__)
        local.__kwdefaults__ = fn.__kwdefaults__
        return local

    impl = bind(aux._call_llm_impl, _relay_sync_completion=completion,
                _retry_same_provider_sync=bind(aux._retry_same_provider_sync, _relay_sync_completion=completion),
                _call_fallback_candidate_sync=bind(aux._call_fallback_candidate_sync, _relay_sync_completion=completion))
    return aux._relay_auxiliary_call(bind(call.__wrapped__, _call_llm_impl=impl))
