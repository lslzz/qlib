"""Offline A-share industry mapping service backed by EastMoney datacenter-web.

Caches normalized instrument -> {name, l1, l2, l3, raw} under
`storage/production/state/industry_map.json` so portfolio risk checks never
depend on fragile live pagination during daily or Friday 14:45 rebalance runs.
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import STORAGE_DIR
from app.services.production.config import load_pipeline_config

_EM_ORGINFO_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
_TMP_SEED_PATH = Path("/tmp/em_industry_map.json")

_MEM_CACHE: dict[str, Any] = {
    "path": None,
    "mtime": 0.0,
    "meta": {},
    "items": {},
}


def industry_cache_path() -> Path:
    """Resolve the persistent industry map path from production config."""
    try:
        cfg = load_pipeline_config()
        state_dir = Path(cfg["paths"]["state_dir"])
    except Exception:
        state_dir = STORAGE_DIR / "production" / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / "industry_map.json"


def normalize_instrument(code: str) -> str:
    """Normalize codes like '600183', '600183.SH', 'sh600183' -> 'SH600183'."""
    raw = (code or "").strip().upper()
    if not raw:
        return ""
    if "." in raw:
        parts = raw.split(".", 1)
        if parts[0].isdigit() and parts[1] in {"SH", "SZ", "BJ"}:
            return f"{parts[1]}{parts[0]}"
        if parts[1].isdigit() and parts[0] in {"SH", "SZ", "BJ"}:
            return f"{parts[0]}{parts[1]}"
    if raw.startswith(("SH", "SZ", "BJ")) and raw[2:].isdigit() and len(raw[2:]) == 6:
        return raw
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) != 6:
        return raw
    if digits.startswith(("5", "6", "9")):
        return f"SH{digits}"
    if digits.startswith(("4", "8")):
        return f"BJ{digits}"
    return f"SZ{digits}"


def parse_em_industry_string(raw_ind: str | None) -> dict[str, str]:
    """Parse EastMoney hyphen-delimited 3-level industry string into l1/l2/l3."""
    text = (raw_ind or "").strip()
    if not text:
        return {"l1": "其他", "l2": "其他", "l3": "其他", "raw": ""}
    parts = [p.strip() for p in text.split("-") if p.strip()]
    l1 = parts[0] if len(parts) >= 1 else "其他"
    l2 = parts[1] if len(parts) >= 2 else l1
    l3 = parts[2] if len(parts) >= 3 else l2
    return {"l1": l1, "l2": l2, "l3": l3, "raw": text}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ind_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _parse_orginfo_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        secucode = str(row.get("SECUCODE") or row.get("SECURITY_CODE") or "").strip()
        inst = normalize_instrument(secucode)
        if not inst or len(inst) != 8 or inst[:2] not in {"SH", "SZ", "BJ"}:
            continue
        raw_ind = (
            row.get("EM2016")
            or row.get("INDUSTRYCSRC1")
            or row.get("IND_NAME")
            or ""
        )
        parsed = parse_em_industry_string(str(raw_ind))
        name = str(row.get("SECURITY_NAME_ABBR") or row.get("ORG_NAME_ABBR") or "").strip()
        out[inst] = {
            "name": name,
            "l1": parsed["l1"],
            "l2": parsed["l2"],
            "l3": parsed["l3"],
            "raw": parsed["raw"],
        }
    return out


def fetch_em_industry_map(timeout: int = 12, page_size: int = 500) -> dict[str, dict[str, str]]:
    """Fetch full A-share industry mapping from EastMoney datacenter-web."""
    result: dict[str, dict[str, str]] = {}
    page = 1
    total_pages = 1
    while page <= total_pages and page <= 30:
        params = urllib.parse.urlencode(
            {
                "reportName": "RPT_F10_BASIC_ORGINFO",
                "columns": "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,EM2016",
                "pageNumber": str(page),
                "pageSize": str(page_size),
                "source": "HSF10",
                "client": "PC",
            }
        )
        req = urllib.request.Request(
            f"{_EM_ORGINFO_URL}?{params}",
            headers={"User-Agent": _UA, "Referer": "https://emweb.securities.eastmoney.com/"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
        block = data.get("result") or {}
        rows = block.get("data") or []
        if not rows:
            break
        result.update(_parse_orginfo_rows(rows))
        total_pages = int(block.get("pages") or 1)
        page += 1
    return result


def _normalize_loaded_payload(raw: Any) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}, {}
    if "items" in raw and isinstance(raw["items"], dict):
        meta = {
            "updated_at": raw.get("updated_at"),
            "source": raw.get("source", "eastmoney"),
            "count": len(raw["items"]),
        }
        items: dict[str, dict[str, str]] = {}
        for k, v in raw["items"].items():
            inst = normalize_instrument(str(k))
            if isinstance(v, dict):
                items[inst] = {
                    "name": str(v.get("name") or ""),
                    "l1": str(v.get("l1") or "其他"),
                    "l2": str(v.get("l2") or v.get("l1") or "其他"),
                    "l3": str(v.get("l3") or v.get("l2") or "其他"),
                    "raw": str(v.get("raw") or ""),
                }
        return items, meta

    # Legacy flat dict format (e.g. /tmp/em_industry_map.json)
    items = {}
    for k, v in raw.items():
        inst = normalize_instrument(str(k))
        if isinstance(v, dict):
            l1 = str(v.get("l1") or "其他")
            l2 = str(v.get("l2") or l1)
            l3 = str(v.get("l3") or l2)
            items[inst] = {
                "name": str(v.get("name") or ""),
                "l1": l1,
                "l2": l2,
                "l3": l3,
                "raw": str(v.get("raw") or ""),
            }
        elif isinstance(v, str):
            parsed = parse_em_industry_string(v)
            items[inst] = {"name": "", **parsed}
    return items, {"updated_at": None, "source": "seed", "count": len(items)}


def _migrate_tmp_seed_if_available(target: Path) -> bool:
    if target.exists() or not _TMP_SEED_PATH.exists():
        return False
    try:
        raw = json.loads(_TMP_SEED_PATH.read_text(encoding="utf-8"))
        items, _ = _normalize_loaded_payload(raw)
        if len(items) < 100:
            return False
        payload = {
            "source": "eastmoney_orginfo",
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "count": len(items),
            "items": items,
        }
        _atomic_write_json(target, payload)
        return True
    except Exception:
        return False


def refresh_industry_map(
    cache_path: Path | None = None,
    timeout: int = 12,
) -> dict[str, Any]:
    """Refresh full A-share industry map from EastMoney and persist atomically."""
    target = cache_path or industry_cache_path()
    items = fetch_em_industry_map(timeout=timeout)
    if not items:
        raise RuntimeError("EastMoney returned empty industry map")
    now_iso = datetime.now().isoformat(timespec="seconds")
    payload = {
        "source": "eastmoney_orginfo",
        "updated_at": now_iso,
        "count": len(items),
        "items": items,
    }
    _atomic_write_json(target, payload)
    _MEM_CACHE["path"] = str(target)
    _MEM_CACHE["mtime"] = target.stat().st_mtime
    _MEM_CACHE["meta"] = {"source": payload["source"], "updated_at": now_iso, "count": len(items)}
    _MEM_CACHE["items"] = items
    return {"ok": True, "count": len(items), "updated_at": now_iso, "path": str(target)}


def load_industry_map(
    cache_path: Path | None = None,
    auto_refresh: bool = False,
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    """Load industry mapping from local cache, optionally bootstrapping if absent."""
    target = cache_path or industry_cache_path()
    if not target.exists() and auto_refresh:
        _migrate_tmp_seed_if_available(target)
    if not target.exists() and auto_refresh:
        try:
            refresh_industry_map(cache_path=target)
        except Exception:
            return {}, {"source": "unavailable", "updated_at": None, "count": 0}
    if not target.exists():
        return {}, {"source": "missing", "updated_at": None, "count": 0}

    mtime = target.stat().st_mtime
    if _MEM_CACHE["path"] == str(target) and _MEM_CACHE["mtime"] == mtime:
        return _MEM_CACHE["items"], _MEM_CACHE["meta"]

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        items, meta = _normalize_loaded_payload(raw)
        _MEM_CACHE["path"] = str(target)
        _MEM_CACHE["mtime"] = mtime
        _MEM_CACHE["meta"] = meta
        _MEM_CACHE["items"] = items
        return items, meta
    except Exception:
        return {}, {"source": "corrupt", "updated_at": None, "count": 0}


def get_industry(
    instrument: str,
    industry_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, str]:
    """Lookup normalized industry metadata for one instrument."""
    inst = normalize_instrument(instrument)
    mapping = industry_map if industry_map is not None else load_industry_map()[0]
    hit = mapping.get(inst)
    if not hit:
        return {"l1": "其他", "l2": "其他", "l3": "其他", "display": "其他"}
    l1 = hit.get("l1") or "其他"
    l2 = hit.get("l2") or l1
    l3 = hit.get("l3") or l2
    display = l2 if l2 != l1 else l1
    return {"l1": l1, "l2": l2, "l3": l3, "display": display}
