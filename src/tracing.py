"""LangSmith tracing shim. If langsmith is installed and LANGCHAIN_TRACING_V2
is set, @traceable records the call; otherwise it is a no-op decorator. Works
both bare (@traceable) and parameterized (@traceable(name=...))."""
from __future__ import annotations
import functools

try:
    from langsmith import traceable as _ls_traceable   # type: ignore
except Exception:                                      # pragma: no cover
    _ls_traceable = None


def traceable(fn=None, **kwargs):
    if fn is not None and callable(fn) and not kwargs:      # bare @traceable
        return _wrap(fn, {})
    def deco(f):
        return _wrap(f, kwargs)
    return deco


def _wrap(f, kwargs):
    if _ls_traceable is None:
        return f
    try:
        return _ls_traceable(**kwargs)(f)
    except Exception:                                  # pragma: no cover
        return f
