"""Board cache: memory + disk, fresh TTL + stale-while-revalidate."""

from __future__ import annotations

import json
import os
import hashlib
import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import STORAGE_DIR

_LOCK = threading.Lock()
_STORE: dict[str, tuple[float, Any]] = {}
_REFRESHING: set[str] = set()
_STAMP: dict[str, tuple[int, int, int]] = {}
_ERRORS: dict[str, str] = {}
_SWEPT = 0.0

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
    tmp = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")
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


def _entry(key: str) -> tuple[float, Any] | None:
    """Disk is authoritative so that writers in other processes are seen at once."""
    path = _disk_path(key)
    try:
        st = path.stat()
        stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        with _LOCK:
            _STORE.pop(key, None)
            _STAMP.pop(key, None)
        return None
    with _LOCK:
        if _STAMP.get(key) == stamp and key in _STORE:
            return _STORE[key]
    item = _read_disk(key)
    if item is None:
        return None
    with _LOCK:
        _STORE[key], _STAMP[key] = item, stamp
    return item


def cache_get(key: str, *, allow_stale: bool = False, ttl: float | None = None) -> Any | None:
    """Return cached value. Fresh if within TTL; optionally stale within MAX_STALE."""
    item = _entry(key)
    if item is None:
        return None
    ts, value = item
    age = time.time() - ts
    if age <= (DEFAULT_TTL if ttl is None else ttl):
        return value
    if allow_stale and age <= MAX_STALE:
        return value
    return None


def cache_age(key: str) -> float | None:
    item = _entry(key)
    return None if item is None else time.time() - item[0]


def cache_is_fresh(key: str, ttl: float | None = None) -> bool:
    age = cache_age(key)
    return age is not None and age <= (DEFAULT_TTL if ttl is None else ttl)


def cache_meta(key: str, *, hit: bool, stale: bool = False) -> dict[str, Any]:
    from datetime import datetime

    item = _entry(key)
    ts = item[0] if item else None
    return {"state": "stale" if stale else "fresh" if hit else "computed",
            "computed_at": datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else None,
            "age_sec": round(time.time() - ts, 1) if ts else None, "error": _ERRORS.get(key),
            "stale_reason": (_ERRORS.get(key) or f"older_than_{int(DEFAULT_TTL)}s") if stale else None}


def refresh_in_background(key: str, fn, name: str = "board-swr") -> bool:
    if not cache_begin_refresh(key):
        return False

    def run() -> None:
        try:
            fn()
            _ERRORS.pop(key, None)
        except Exception as e:
            _ERRORS[key] = f"refresh_failed:{type(e).__name__}"
        finally:
            cache_end_refresh(key)

    threading.Thread(target=run, daemon=True, name=name).start()
    return True


def fingerprint(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def release_key() -> str:
    """Identity of the live signal for cache keys."""
    try:
        from app.services.production.config import load_pipeline_config
        from app.services.production.publication import current_signal_paths

        cur = current_signal_paths(load_pipeline_config())
        if cur["release_id"]:
            return str(cur["release_id"])
        return f"legacy-{file_stamp(cur['pred'])}-{file_stamp(cur['tradeable'])}" if cur["pred"].exists() else "none"
    except Exception:
        return "unknown"


def file_stamp(path: Path) -> str:
    try:
        st = path.stat()
        return f"{st.st_mtime_ns}-{st.st_size}"
    except OSError:
        return "none"


def cache_set(key: str, value: Any) -> None:
    """Store the serialized form so every process reads the same object."""
    _write_disk(key, time.time(), value)
    with _LOCK:
        _STAMP.pop(key, None)
        _ERRORS.pop(key, None)
    _sweep()


def _sweep() -> None:
    global _SWEPT
    now = time.time()
    if now - _SWEPT < 3600:
        return
    _SWEPT = now
    for p in _DISK_DIR.glob("*.json"):
        try:
            if now - p.stat().st_mtime > MAX_STALE:
                p.unlink()
        except OSError:
            pass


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
    keys: list[str] | None = None
    with _LOCK:
        if prefix is None:
            _STORE.clear()
            _STAMP.clear()
            _REFRESHING.clear()
            _ERRORS.clear()
        else:
            keys = [x for x in _STORE if x.startswith(prefix)]
            for k in keys:
                _STORE.pop(k, None)
                _STAMP.pop(k, None)
                _REFRESHING.discard(k)
    for p in (_DISK_DIR.glob("*.json") if keys is None else map(_disk_path, keys)):
        try:
            p.unlink()
        except OSError:
            pass
