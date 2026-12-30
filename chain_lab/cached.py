"""Prefix reuse for text and complete Chat tool exchanges."""
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from .bridge import native_attempt, prefix_active, prefix_attempt
from .runtime import RuntimeAdapter
from .thinking import summary_transport
from .tool_rows import clean, validate_rows
from .brief import build_brief

_window = ContextVar('chain_lab_window', default=None)


def encoded(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False).encode()


def detached(prepare):
    # A transport may mutate a payload before retrying the same attempt.
    def dispatch(scope, aux):
        return deepcopy(prepare(scope, aux))
    return dispatch


def _usage(response):
    def field(obj, name):
        return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)

    usage = field(response, 'usage')
    total = field(usage, 'prompt_tokens')
    if type(total) is not int or total < 0:
        total = None
    counts = (field(field(usage, 'prompt_tokens_details'), 'cached_tokens'),
              field(usage, 'prompt_cache_hit_tokens'), field(usage, 'cached_tokens'))
    cached = next((v for v in counts if type(v) is int and total is not None and 0 <= v <= total), None)
    return {'prompt_tokens': total, 'cached_tokens': cached}


class _PrefixDeliveryError(RuntimeError):
    """The request may already have reached the provider."""


class PrefixMixin:
    chain_compaction_thinking: bool | None = False
    _sent = None
    _lab = None
    prefix_usage = None
    prefix_status = 'cold'

    @contextmanager
    def lab_runtime(self, dispatch):
        if self._lab is not None or not callable(dispatch):
            raise RuntimeError('chain_lab needs an idle engine and a lab dispatcher')
        self._clear_prefix()
        lab = self._lab = RuntimeAdapter(self, dispatch)
        try:
            yield lab
        finally:
            if self._lab is lab:
                self._lab = self._sent = None

    def observe_chat_prefix(self, scope, fields):
        self._sent = None
        try:
            self._observe(scope, fields)
        except (TypeError, ValueError, KeyError, RecursionError, OverflowError):
            return

    def _observe(self, scope, fields):
        if not scope or type(fields) is not dict or fields.get('tool_choice') not in (None, 'none', 'auto'):
            return
        if set(fields) - {'messages', 'model', 'tools', 'tool_choice', 'prompt_cache_key'}:
            return
        rows = fields['messages']
        if type(rows) is not list or not rows:
            return
        has_calls = validate_rows(rows)
        if rows[0]['role'] != 'system':
            return
        # Keep only hashes of conversation messages, not a second transcript.
        static = {k:v for k,v in fields.items() if k not in ('messages', 'model')}
        static['messages'] = [rows[0]]
        if has_calls or static.get('tools'):
            static['tool_choice'] = 'none'
        frozen = encoded(static).decode()
        clean(frozen)
        self._sent = scope, frozen, tuple(hashlib.sha256(encoded(x)).digest() for x in rows[1:])

    def _summary_call_llm(self):
        lab = self._lab
        call = lab.send if lab else summary_transport(super()._summary_call_llm(), self.chain_compaction_thinking)

        def measured(**kwargs):
            if not prefix_active(self):
                return call(**kwargs)
            self.prefix_status = 'standard'
            self.prefix_usage = None
            try:
                response = call(**kwargs)
            except Exception as exc:
                if self.prefix_status == 'prefix-requested':
                    raise _PrefixDeliveryError('prefix delivery uncertain') from exc
                raise
            finally:
                if self._lab is lab:
                    self._sent = None
            if self._lab is lab and self.prefix_status == 'prefix-requested':
                try:
                    self.prefix_usage = _usage(response)
                except Exception:
                    # Optional provider telemetry cannot invalidate a summary.
                    self.prefix_usage = None
            return response
        return measured

    def _on_summary_failure(self, e, turns_to_summarize, focus_topic, memory_context):
        if not isinstance(e, _PrefixDeliveryError):
            return super()._on_summary_failure(e, turns_to_summarize, focus_topic, memory_context)
        # The core normally retries a distinct aux route on the main model.
        # Preserve the transcript instead of sending a second, flattened copy.
        from agent.conversation_compression import _raise_if_stale_attempt

        _raise_if_stale_attempt(self)
        self._last_summary_network_failure = True
        self._last_summary_error = str(e)
        self._record_compression_failure_cooldown(60, self._last_summary_error)
        return None

    def _record_summary_success(self, summary):
        # Publishing a changed chain invalidates even an otherwise matching head.
        self._sent = None
        return super()._record_summary_success(summary)

    def _clear_prefix(self):
        self._lab = None
        self._sent = None
        self.prefix_usage = None
        self.prefix_status = 'cold'

    def on_session_reset(self):
        self._clear_prefix()
        super().on_session_reset()

    def on_session_start(self, session_id, **kwargs):
        self._clear_prefix()
        parent = getattr(self, '_session_id', None)
        rotation = parent and kwargs.get('boundary_reason') == 'compression' and kwargs.get('old_session_id') == parent
        if session_id != parent and not rotation:
            self._previous_summary = None
        return super().on_session_start(session_id, **kwargs)

    def on_session_end(self, session_id, messages):
        self._clear_prefix()
        return super().on_session_end(session_id, messages)

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context='',
                 bypass_cooldown=False, fresh_summary=False):
        self.prefix_usage = None
        self.prefix_status = 'standard'
        token = _window.set((self, [], 0))
        try:
            return super().compress(messages, current_tokens, focus_topic, force, memory_context,
                                    bypass_cooldown, fresh_summary)
        finally:
            _window.reset(token)
            self._sent = None

    def _plan_compaction_window(self, messages):
        plan = super()._plan_compaction_window(messages)
        rows, pruned, start, end = plan
        current = _window.get()
        if current and current[0] is self and not pruned and self._sent:
            _window.set((self, rows[:end], start) if self._matches_history(messages) else None)
        return plan

    def _matches_history(self, history):
        # A matching head alone does not establish that the retained tail
        # belongs to this observation. Allow new turns after the sent history.
        _, frozen, sent = self._sent
        try:
            if history and history[0].get('role') == 'system':
                if encoded(history[0]) != encoded(json.loads(frozen)['messages'][0]):
                    return False
                history = history[1:]
            return len(history) >= len(sent) and all(
                hashlib.sha256(encoded(row)).digest() == digest for row, digest in zip(history, sent)
            )
        except (AttributeError, TypeError, ValueError, RecursionError, OverflowError):
            return False

    def _generate_summary(self, turns_to_summarize, focus_topic=None, memory_context='', bypass_cooldown=False):
        candidate = None
        window = _window.get()
        self.prefix_status = 'standard'
        self.prefix_usage = None
        if ((native_attempt or self._lab) and window and window[0] is self and self._sent and not memory_context
                and (not self._previous_summary or self._appendable())):
            candidate = self._candidate(window, turns_to_summarize)
        with prefix_attempt(candidate, self):
            return super()._generate_summary(turns_to_summarize, focus_topic, memory_context, bypass_cooldown)

    def _candidate(self, window, turns):
        try:
            return self._validated_candidate(window, turns)
        except (TypeError, ValueError, KeyError, RecursionError, OverflowError):
            return None

    def _validated_candidate(self, window, turns):
        _, rows, start = window
        snapshot = self._sent
        expected, frozen, sent = snapshot
        patch = json.loads(frozen)
        has_calls = validate_rows(rows)
        if rows and rows[0]['role'] == 'system':
            if rows[:1] != patch['messages']:
                return None
            rows, start = rows[1:], max(0, start-1)
        # A reply after a user prompt or completed tools is not itself a cache hit.
        if not turns or not rows or len(rows) > len(sent)+1 or rows[-1]['role'] != 'assistant':
            return None
        if len(rows) > len(sent) and (len(rows)<2 or rows[-2]['role'] not in ('user', 'tool')):
            return None
        if rows[-len(turns):] != turns or len(rows)-len(turns)<start:
            return None
        prev = self._previous_summary
        if prev and not any(r['role'] != 'tool' and prev in (r.get('content') or '') for r in rows[:-len(turns)]):
            return None
        wire = [encoded(row) for row in rows]
        for data, expected_hash in zip(wire, sent):
            if hashlib.sha256(data).digest() != expected_hash:
                return None
        prior = getattr(self, 'last_prompt_tokens', 0) or 0
        upper = sum(len(data) + 16 for data in wire) + len(frozen.encode())
        extra = len(wire[-1]) + 16 if len(rows)>len(sent) else 0
        budget = max(upper, prior + extra) if has_calls or prior <= 0 else prior + extra
        if budget + 16384 + max(8192, getattr(self, 'max_tokens', 0) or 0) >= self.context_length:
            return None
        patch['messages'] += [json.loads(data) for data in wire]

        @detached
        def prepare(scope, aux):
            if (self._sent is not snapshot or scope != expected
                    or aux.get('tools') is not None or aux.get('tool_choice') is not None):
                return None
            if aux.get('prompt_cache_key') not in (None, patch.get('prompt_cache_key')):
                return None
            messages = aux.get('messages')
            if type(messages) is not list or len(messages) < 2 or messages[-1].get('role') != 'user':
                return None
            instruction = messages[0]
            if instruction['role'] != 'system' or len(instruction['content'].encode()) > 12000:
                return None
            brief = build_brief(instruction['content'], len(turns))
            self.prefix_status = 'prefix-requested'
            return {**patch, 'messages': patch['messages'] + [{'role':'user','content':brief}]}
        return prepare