"""Tracing through the agentic-observability-platform SDK, or nothing when it isn't configured.

The platform is on when LANGFUSE_PUBLIC_KEY is set (and OTEL_EXPORTER_OTLP_ENDPOINT points at its Collector).
Without it the agent runs the same, untraced, so step 1 works before the platform is wired up.
"""
from __future__ import annotations

import contextlib
import logging
import os
from functools import wraps

log = logging.getLogger("analyst.tracing")
_enabled = False


def init() -> bool:
    global _enabled
    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        log.info("Tracing off: LANGFUSE_PUBLIC_KEY not set")
        return False
    try:
        from agentic_observability_sdk import get_tracer

        get_tracer()
        _enabled = True
        log.info("Tracing on: project %s", os.getenv("LANGFUSE_PROJECT", "(platform default)"))
    except Exception:
        log.exception("Tracing off: the observability SDK failed to start")
    return _enabled


def enabled() -> bool:
    return _enabled


def trace_agent(name: str, tags: list[str] | None = None):
    def decorator(fn):
        traced = None

        @wraps(fn)
        def wrapper(*args, **kwargs):
            nonlocal traced
            if not _enabled:
                return fn(*args, **kwargs)
            if traced is None:
                from agentic_observability_sdk import trace_agent as sdk_trace_agent

                traced = sdk_trace_agent(name=name, tags=tags)(fn)
            return traced(*args, **kwargs)
        return wrapper
    return decorator


def attributes(user_id: str | None = None, session_id: str | None = None):
    if not _enabled:
        return contextlib.nullcontext()
    from agentic_observability_sdk import trace_attributes

    return trace_attributes(user_id=user_id, session_id=session_id)


def callbacks() -> list:
    """LangChain callbacks that record every LLM and tool call on the current trace."""
    if not _enabled:
        return []
    from agentic_observability_sdk import get_langchain_handler

    handler = get_langchain_handler()
    return [handler] if handler else []


def shutdown() -> None:
    if _enabled:
        from agentic_observability_sdk import shutdown as sdk_shutdown

        sdk_shutdown()
