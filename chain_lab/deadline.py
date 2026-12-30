"""Bound the caller's wait even when a synchronous provider ignores cancellation."""
from concurrent.futures import Future
from contextvars import copy_context
from copy import copy, deepcopy
from threading import BoundedSemaphore, Event, Thread
from time import monotonic

from agent import auxiliary_client as aux
from agent.compaction.attempt import _raise_if_stale_attempt

from .bridge import prefix_attempt

# No submission queue. A stuck provider costs one slot until it actually returns.
_slots = BoundedSemaphore(4)


def call_merge(engine, messages, started, policy, deadline) -> str:
    """Use the append's absolute deadline; only the owner may accept a result."""
    # The host can extend its own stream deadline but not the append budget.
    host_limit = getattr(aux._aux_stream_deadline, 'value', None)

    def limit():
        host = host_limit() if callable(host_limit) else host_limit
        return deadline if host is None else min(deadline, host)

    def remaining():
        # Hermes keeps the hard-stop source in the owner's thread-local scope.
        _raise_if_stale_attempt(engine)
        if engine._compression_cancelled() or aux._aux_interrupt_cancel_requested():
            raise aux.AuxiliaryExplicitCancellation()
        left = limit() - monotonic()
        if left <= 0:
            raise TimeoutError('chain merge deadline expired')
        return left

    remaining()
    caller = copy(engine)
    caller.prefix_status = 'standard'
    caller.prefix_usage = None
    caller._active_compression_telemetry = None
    payload = deepcopy(messages)
    stop = Event()
    caller._compression_cancelled_check = stop.is_set
    outcome = Future()
    slots = _slots

    def invoke():
        try:
            with (
                prefix_attempt(None),
                aux.aux_interrupt_protection(cancel_event=stop),
                aux.aux_stream_deadline(limit),
            ):
                if stop.is_set() or monotonic() >= limit():
                    raise TimeoutError('chain merge deadline expired')
                result = caller._call_summary_llm(payload, started, policy)
        except BaseException as exc:
            outcome.set_exception(exc)
        else:
            outcome.set_result(result)
        finally:
            slots.release()

    worker = Thread(target=copy_context().run, args=(invoke,), name='chain-lab-merge', daemon=True)
    remaining()
    if not slots.acquire(blocking=False):
        raise TimeoutError('chain merge workers busy')
    try:
        worker.start()
    except BaseException:
        slots.release()
        raise
    try:
        while worker.is_alive():
            worker.join(min(0.02, remaining()))
        remaining()
        return outcome.result(timeout=0)
    finally:
        stop.set()
