"""Board cache: memory + disk, fresh TTL + stale-while-revalidate."""

from __future__ import annotations

import json
import hashlib
import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import STORAGE_DIR

_LOCK = threading.Lock()
_STORE: dict[str, tuple[float, Any]] = {}
_REFRESHING: set[str] = set()

# Fresh window: serve as hot. After this, still serve stale up to MAX_STALE
# while a background refresh may run.
DEFAULT_TTL = 900.0  # 15 min
MAX_STALE = 6 * 3600.0  # 6 h
_DISK_DIR = STORAGE_DIR / "board_cache"
_DISK_DIR.mkdir(parents=True, exist_ok=True)


def _disk_path(key: str) -> Path:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return _DISK_DIR / f"{digest}.json"


def _read_disk(key: str) -> tuple[float, Any] | None:
    path = _disk_path(key)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        ts = float(payload.get("ts") or 0)
        value = payload.get("value")
        if value is None:
            return None
        return ts, value
    except Exception:
        return None


def _write_disk(key: str, ts: float, value: Any) -> None:
    path = _disk_path(key)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(
            json.dumps({"ts": ts, "value": value}, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        tmp.replace(path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def cache_get(key: str, *, allow_stale: bool = False) -> Any | None:
    """Return cached value. Fresh if within TTL; optionally stale within MAX_STALE."""
    now = time.time()
    with _LOCK:
        item = _STORE.get(key)
    if item is None:
        item = _read_disk(key)
        if item is not None:
            with _LOCK:
                _STORE[key] = item
    if item is None:
        return None
    ts, value = item
    age = now - ts
    if age <= DEFAULT_TTL:
        return value
    if allow_stale and age <= MAX_STALE:
        return value
    return None


def cache_age(key: str) -> float | None:
    with _LOCK:
        item = _STORE.get(key)
    if item is None:
        item = _read_disk(key)
    if item is None:
        return None
    return time.time() - item[0]


def cache_is_fresh(key: str) -> bool:
    age = cache_age(key)
    return age is not None and age <= DEFAULT_TTL


def cache_set(key: str, value: Any) -> None:
    ts = time.time()
    with _LOCK:
        _STORE[key] = (ts, value)
        _REFRESHING.discard(key)
    _write_disk(key, ts, value)


def cache_begin_refresh(key: str) -> bool:
    """Return True if caller should run refresh (not already refreshing)."""
    with _LOCK:
        if key in _REFRESHING:
            return False
        _REFRESHING.add(key)
        return True


def cache_end_refresh(key: str) -> None:
    with _LOCK:
        _REFRESHING.discard(key)


def cache_clear(prefix: str | None = None) -> None:
    with _LOCK:
        if prefix is None:
            _STORE.clear()
            _REFRESHING.clear()
        else:
            for k in [x for x in _STORE if x.startswith(prefix)]:
                _STORE.pop(k, None)
                _REFRESHING.discard(k)
    if prefix is None:
        for p in _DISK_DIR.glob("*.json"):
            try:
                p.unlink()
            except Exception:
                pass
