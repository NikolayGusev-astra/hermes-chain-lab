"""Optional per-attempt Chat prefix hook. Never persist credentials or send them to plugins."""
from contextvars import ContextVar
from contextlib import contextmanager
import hashlib
import hmac
import json
import secrets
from urllib.parse import urlsplit

_KEY = secrets.token_bytes(32)
_hook = ContextVar('chain_lab_request', default=None)
try:
    from agent.compaction.prefix_bridge import prefix_attempt as native_attempt
except ModuleNotFoundError as exc:
    if exc.name != 'agent.compaction.prefix_bridge':
        raise
    native_attempt = None
_FIELDS = ('messages', 'tools', 'tool_choice', 'prompt_cache_key', 'model')


# Only known Chat controls may be ignored when comparing the prompt route.
_CHAT = set(_FIELDS) | {'extra_headers', 'extra_query', 'extra_body', 'stream', 'timeout',
                        'temperature', 'top_p', 'max_tokens', 'max_completion_tokens',
                        'frequency_penalty', 'presence_penalty', 'seed', 'stop', 'service_tier'}


def _scope(client, request):
    url = str(client.base_url)
    parts = urlsplit(url)
    if (parts.scheme != 'https' or not parts.hostname or parts.username is not None
            or parts.query or parts.fragment or not getattr(client, 'api_key', None)):
        return None
    if set(request) - _CHAT or request.get('stream', False) is not False:
        return None
    if type(request.get('model')) is not str or not request['model'].strip():
        return None
    if request.get('extra_query') or request.get('extra_body'):
        return None
    defaults = {k: v for k, v in client.default_headers.items() if type(v).__name__ != 'Omit'}
    identity = [id(type(client)), url, client.api_key, getattr(client, 'organization', None), getattr(client, 'project', None),
                request['model'], request.get('extra_headers') or {}, defaults,
                getattr(client, 'default_query', {}), request.get('service_tier')]
    return hmac.digest(_KEY, json.dumps(identity, sort_keys=True, allow_nan=False).encode(), hashlib.sha256)


def observe_chat(agent, client, request):
    engine = getattr(agent, 'context_compressor', None)
    hook = getattr(type(engine), 'observe_chat_prefix', None)
    if hook is None:
        return
    try:
        hook(engine, None, None)
        scope = _scope(client, request)
        if scope is not None:
            hook(engine, scope, {k: request[k] for k in _FIELDS if k in request})
    except Exception:
        # An optional cache optimization must not block a working main call.
        return


@contextmanager
def prefix_attempt(callback, owner=None):
    # Context copies outlive reset(token); invalidate the captured callback too.
    binding = [owner, callback]

    def guarded(scope, fields):
        hook = binding[1]
        return hook(scope, fields) if hook is not None else None

    token = _hook.set(binding)
    try:
        if native_attempt:
            with native_attempt(guarded if callback and not getattr(owner, '_lab', None) else None):
                yield
        else:
            yield
    finally:
        binding[:] = (None, None)
        _hook.reset(token)


def prefix_active(owner):
    engine, hook = _hook.get() or (None, None)
    return engine is owner and hook is not None


def prefix_request(owner, client, kwargs):
    engine, hook = _hook.get() or (None, None)
    if engine is owner and hook is not None:
        try:
            scope = _scope(client, kwargs)
            if scope is not None:
                patch = hook(scope, {k: kwargs[k] for k in _FIELDS if k in kwargs})
                if patch and set(patch) <= set(_FIELDS) - {'model'}:
                    return {**kwargs, **patch}
        except Exception:
            pass
    return kwargs