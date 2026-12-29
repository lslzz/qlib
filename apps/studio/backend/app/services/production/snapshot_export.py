"""JSON-only export of one live release for companion consumers such as lslzz."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.publication import (
    OFFICIAL_TRADEABLE,
    Release,
    day_owner,
    PublishError,
    StaleBase,
    _atomic_bytes,
    _fsync_dir,
    _sha256,
    current_release_id,
    open_current,
)

SCHEMA = "studio_snapshot_v1"
REQUIRED = ("pred_latest.meta.json", "pred_latest_day.json", "latest_eval.json")
OPTIONAL = {"factor_gates_latest.json": ("report_dir", "factor_gates_latest.json"),
            "accepted_factors.json": ("state_dir", "accepted_factors.json"),
            "weekly_report.json": ("report_dir", "weekly_report.json")}


def export_root(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["signal_dir"]).parent / "snapshots"


def _clean(x: Any) -> Any:
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _bytes(obj: Any) -> bytes:
    return json.dumps(_clean(obj), ensure_ascii=False, sort_keys=True, default=str, allow_nan=False).encode("utf-8")


def _day_scores(cfg: dict[str, Any], rel: Release) -> dict[str, Any]:
    pred = rel.load(OFFICIAL_TRADEABLE)
    if pred.empty:
        raise PublishError(f"release {rel.release_id} has no tradeable scores")
    last = pred.index.get_level_values("datetime").max()
    s = pred["score"].xs(last, level="datetime").astype(float)
    scores = {}
    for code, v in s.items():
        if math.isfinite(v):
            c = str(code)
            scores[c[2:] if c[:2] in ("SH", "SZ", "BJ") else c[-6:].zfill(6)] = v
    asof = str(pd.Timestamp(last).date())
    owner = rel.ledger().get(asof)
    src = day_owner(cfg, rel, asof).meta
    return {"asof": str(pd.Timestamp(last).date()), "meta_asof": rel.meta.get("asof"),
            "published_at": rel.meta.get("published_at"), "source": rel.meta.get("producer"),
            "release_id": rel.release_id, "scores_release_id": owner,
            "scores_model_version": src.get("model_version"), "scores_effective_from": src.get("effective_from"), "signal_file": OFFICIAL_TRADEABLE,
            "n": len(scores), "label": "RET5 cross-section score", "label_id": rel.meta.get("label_id"),
            "scores": scores}


def _umask() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("Umask:"):
            return int(line.split()[1], 8)
    return 0o022


def _write(path: Path, data: bytes) -> None:
    with path.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def verify_snapshot(path: Path) -> dict[str, Any]:
    """Check that a snapshot directory is complete and unchanged."""
    try:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PublishError(f"snapshot {path.name}: unreadable manifest") from e
    if manifest.get("schema_version") != SCHEMA or manifest.get("snapshot_id") != path.name \
            or manifest.get("status") != "complete":
        raise PublishError(f"snapshot {path.name}: unexpected manifest")
    files = {f["name"]: f for f in manifest.get("files") or []}
    if set(REQUIRED) - set(files):
        raise PublishError(f"snapshot {path.name}: missing required files")
    for name, f in files.items():
        p = path / name
        if Path(name).name != name or not name.endswith(".json") or p.is_symlink() or not p.is_file() \
                or p.stat().st_size != f["size"] or _sha256(p) != f["sha256"]:
            raise PublishError(f"snapshot {path.name}: {name} does not match manifest")
    day = json.loads((path / "pred_latest_day.json").read_text(encoding="utf-8"))
    ev = json.loads((path / "latest_eval.json").read_text(encoding="utf-8"))
    if day.get("release_id") != manifest["release_id"] or \
            (ev.get("identity") or {}).get("release_id") != manifest["release_id"]:
        raise PublishError(f"snapshot {path.name}: files belong to different releases")
    return manifest


def read_current_snapshot(cfg: dict[str, Any]) -> tuple[Path, dict[str, Any]] | None:
    """Resolve the pointer once so every file comes from one snapshot."""
    root = export_root(cfg)
    ptr = root / "CURRENT.json"
    if not ptr.is_file():
        return None
    cur = json.loads(ptr.read_text(encoding="utf-8"))
    path = root / str(cur["snapshot_id"])
    manifest = verify_snapshot(path)
    if manifest["release_id"] != cur.get("release_id"):
        raise PublishError("snapshot pointer and manifest disagree")
    return path, manifest


def export_snapshot(cfg: dict[str, Any]) -> dict[str, Any]:
    from app.services.production.factor_contract import FactorRejected, validate_factor
    from app.services.production.factor_promote import load_promoted, quarantined_factors

    rel = open_current(cfg)
    if rel is None:
        raise PublishError("no current release to export")
    rel.verify()
    ev_path = Path(cfg["paths"]["report_dir"]) / "latest_eval.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.is_file() else {}
    if (ev.get("identity") or {}).get("release_id") != rel.release_id:
        raise PublishError(f"latest_eval is not bound to release {rel.release_id}")
    files: dict[str, bytes] = {
        "pred_latest.meta.json": _bytes({k: v for k, v in rel.meta.items() if k not in ("signal_path", "model_dir")}),
        "pred_latest_day.json": _bytes(_day_scores(cfg, rel)),
        "latest_eval.json": _bytes(ev),
    }
    missing = []
    for name, (base, fn) in OPTIONAL.items():
        p = Path(cfg["paths"][base]) / fn
        if p.is_file():
            files[name] = _bytes(json.loads(p.read_text(encoding="utf-8")))
        else:
            missing.append(name)
    held = {q["name"] for q in quarantined_factors(cfg)}
    registry = []
    for f in load_promoted(cfg).get("factors") or []:
        if not isinstance(f, dict) or f.get("name") in held:
            continue
        try:
            spec = validate_factor(str(f.get("expression") or ""))
        except FactorRejected:
            continue
        registry.append({"name": f.get("name"), "expression": spec.expression, **spec.to_dict(),
                         "data_version": f.get("data_version")})
    files["factor_registry.json"] = _bytes({"factors": registry, "usage": "supporting_evidence"})

    body = {"release_id": rel.release_id, "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}
    sid = f"{rel.meta.get('asof')}-{hashlib.sha256(_bytes(body)).hexdigest()[:16]}"
    root = export_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    final = root / sid
    with (root / ".export.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        now_cur = current_release_id(cfg)
        if now_cur != rel.release_id:
            raise StaleBase(f"current release is {now_cur}; not exporting {rel.release_id}")
        reuse = final.is_dir()
        if reuse:
            try:
                verify_snapshot(final)
            except PublishError:
                reuse = False
                broken = Path(tempfile.mkdtemp(prefix=".tmp-broken-", dir=root))
                os.replace(final, broken)
                shutil.rmtree(broken, ignore_errors=True)
        if not reuse:
            tmp = Path(tempfile.mkdtemp(prefix=f".tmp-{sid}-", dir=root))
            try:
                os.chmod(tmp, 0o775 & ~_umask())
                listing = []
                for name, data in files.items():
                    _write(tmp / name, data)
                    listing.append({"name": name, "size": len(data), "sha256": body["files"][name],
                                    "required": name in REQUIRED})
                manifest = {"snapshot_id": sid, "schema_version": SCHEMA, "asof": rel.meta.get("asof"),
                            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "release_id": rel.release_id, "model_version": rel.meta.get("model_version"),
                            "effective_from": rel.meta.get("effective_from"), "status": "complete",
                            "files": listing, "missing_optional": missing}
                _write(tmp / "manifest.json", _bytes(manifest))
                _fsync_dir(tmp)
                os.replace(tmp, final)
                _fsync_dir(root)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        _atomic_bytes(root / "CURRENT.json", _bytes({"snapshot_id": sid, "release_id": rel.release_id,
                                                      "asof": rel.meta.get("asof")}))
        keep = int((cfg.get("publication") or {}).get("keep_snapshots") or 30)
        for p in root.glob(".tmp-*"):
            shutil.rmtree(p, ignore_errors=True)
        old = sorted((p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name != sid),
                     key=lambda p: p.stat().st_mtime)
        for p in old[: max(0, len(old) - keep + 1)]:
            shutil.rmtree(p, ignore_errors=True)
    return {"ok": True, "snapshot_id": sid, "release_id": rel.release_id, "path": str(final),
            "missing_optional": missing}
