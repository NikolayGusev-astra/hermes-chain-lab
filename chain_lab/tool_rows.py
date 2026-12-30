"""Validate complete Chat tool exchanges as historical data only."""
import json
import re

from agent.compaction.attempt import _redact_compaction_text


def clean(text):
    if type(text) is not str or _redact_compaction_text(text) != text:
        raise ValueError('unsafe text')
    text.encode()


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('ambiguous arguments')
    return obj


def _arguments(raw):
    clean(raw)
    obj = json.loads(raw, object_pairs_hook=_object)
    if type(obj) is not dict:
        raise ValueError('expected argument object')
    # Check decoded key/value relationships as well as escaped string leaves.
    clean(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    stack = [obj]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            stack.extend(value)
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
        elif isinstance(value, str):
            clean(value)


def _identifier(value):
    clean(value)
    if not value or any(c.isspace() or not c.isprintable() for c in value):
        raise ValueError('invalid call id')
    return value


def _call_id(call):
    if (type(call) is not dict or set(call) != {'id', 'type', 'function'}
            or call['type'] != 'function'):
        raise ValueError('unsupported call')
    fn = call['function']
    if type(fn) is not dict or set(fn) != {'name', 'arguments'}:
        raise ValueError('unsupported function')
    clean(fn['name'])
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', fn['name']):
        raise ValueError('invalid function name')
    _arguments(fn['arguments'])
    return _identifier(call['id'])


def validate_rows(rows):
    seen, pending = set(), set()
    for row in rows:
        if type(row) is not dict:
            raise ValueError('unsupported message')
        role = row.get('role')
        if pending:
            if role != 'tool' or set(row) != {'role', 'tool_call_id', 'content'}:
                raise ValueError('expected tool result')
            clean(row['content'])
            pending.remove(_identifier(row['tool_call_id']))
        elif role == 'assistant' and 'tool_calls' in row:
            calls = row['tool_calls']
            if (set(row) - {'role', 'content', 'tool_calls'} or type(calls) is not list
                    or not calls):
                raise ValueError('unsupported tool message')
            if row.get('content') is not None:
                clean(row['content'])
            for call in calls:
                key = _call_id(call)
                if key in seen:
                    raise ValueError('duplicate call id')
                seen.add(key)
                pending.add(key)
        elif role in ('system', 'assistant', 'user') and set(row) == {'role', 'content'}:
            clean(row['content'])
        else:
            raise ValueError('unsupported message')
    if pending:
        raise ValueError('missing results')
    return bool(seen)
