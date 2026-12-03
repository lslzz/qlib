"""Short TTL in-memory cache for decision boards (leaders/focus)."""

from __future__ import annotations

import threading
import time
from typing import Any

_LOCK = threading.Lock()
_STORE: dict[str, tuple[float, Any]] = {}
DEFAULT_TTL = 90.0


def cache_get(key: str) -> Any | None:
    now = time.time()
    with _LOCK:
        item = _STORE.get(key)
        if not item:
            return None
        ts, value = item
        if now - ts > DEFAULT_TTL:
            _STORE.pop(key, None)
            return None
        return value


def cache_set(key: str, value: Any) -> None:
    with _LOCK:
        _STORE[key] = (time.time(), value)


def cache_clear(prefix: str | None = None) -> None:
    with _LOCK:
        if prefix is None:
            _STORE.clear()
            return
        for k in [x for x in _STORE if x.startswith(prefix)]:
            _STORE.pop(k, None)
