"""JSON-only export of one live release for companion consumers such as lslzz."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.publication import (
    OFFICIAL_TRADEABLE,
    Release,
    OFFICIAL,
    official_days,
    PublishError,
    StaleBase,
    _atomic_bytes,
    _fsync_dir,
    _sha256,
    current_release_id,
    open_current,
    open_release,
)

SCHEMA = "studio_snapshot_v1"
REQUIRED = ("pred_latest.meta.json", "pred_latest_day.json", "latest_eval.json")
OPTIONAL = {"factor_gates_latest.json": ("report_dir", "factor_gates_latest.json"),
            "accepted_factors.json": ("state_dir", "accepted_factors.json"),
            "weekly_report.json": ("report_dir", "weekly_report.json")}


# Kept beside the pointer so consumers of studio_snapshot_v1 keep reading unchanged snapshots.
ORDER, ORDER_PROTOCOL, ORDER_KEEP, LINEAGE_KEEP = "ORDER.json", "snapshot_order_v1", 100, 100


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
    src = official_days(cfg, rel, [asof])[asof]
    if src.get("problem") in ("owner_missing", "owner_unknown", "ledger_unreadable", "section_altered"):
        raise PublishError(f"release {rel.release_id}: scores of {asof} unverifiable ({src['problem']})")
    if asof != rel.meta.get("asof"):
        raise PublishError(f"release {rel.release_id}: tradeable scores end {asof}, release says {rel.meta.get('asof')}")
    return {"asof": asof, "meta_asof": rel.meta.get("asof"),
            "published_at": rel.meta.get("published_at"), "source": rel.meta.get("producer"),
            "release_id": rel.release_id, "scores_release_id": src["owner"],
            "scores_model_version": src.get("model_version"), "scores_effective_from": src.get("effective_from"),
            "scores_published_at": src.get("published_at"), "scores_data_version": src.get("data_version"),
            "scores_digest": src.get("digest"), "scores_status": src.get("problem") or "forward_published",
            "signal_file": OFFICIAL_TRADEABLE,
            "n": len(scores), "label": "RET5 cross-section score",
            "label_id": src.get("label_id") or rel.meta.get("label_id"),
            "scores": scores}


def _check_eval(rel: Release, ev: dict[str, Any], day: dict[str, Any]) -> None:
    from app.services.production.evaluate import EVAL_PROTOCOL

    ident = ev.get("identity") or {}
    want = {"release_id": rel.release_id, "asof": rel.meta.get("asof"), "label_id": rel.meta.get("label_id"),
            "data_version": rel.meta.get("data_version"), "score_kind": OFFICIAL,
            "scores_release_id": day["scores_release_id"], "evaluation_protocol": EVAL_PROTOCOL}
    bad = [k for k, v in want.items() if k not in ident or ident[k] != v]
    if bad:
        raise PublishError(f"latest_eval does not describe release {rel.release_id}: {','.join(bad)}")
    end = (ev.get("range") or {}).get("end")
    if end and end > day["asof"]:
        raise PublishError(f"latest_eval window ends {end}, after {day['asof']}")


def _optional_problem(cfg: dict[str, Any], rel: Release, name: str, obj: Any) -> str | None:
    from app.services.production.factor_contract import FactorRejected, validate_factor
    from app.services.production.factor_gate import PROTOCOL as FACTOR_PROTOCOL
    from app.services.production.factor_promote import quarantine_reason
    from app.services.production.universe import ExecutionScope

    version = rel.meta.get("data_version")
    if not version:
        return "release_without_data_version"
    if name == "weekly_report.json":
        if not isinstance(obj, dict) or obj.get("artifact") != "weekly_summary":
            return "not_a_weekly_summary"
        if obj.get("data_version") != version:
            return "other_data_version"
        if obj.get("release_id") != rel.release_id:
            return "other_release"
        if obj.get("asof") != rel.meta.get("asof"):
            return "other_asof"
        if obj.get("status") != "ok":
            return f"status:{obj.get('status')}"
        return None
    if name == "factor_gates_latest.json":
        if not isinstance(obj, dict) or obj.get("protocol") != FACTOR_PROTOCOL:
            return "protocol"
        if obj.get("data_version") != version:
            return "other_data_version"
        if (obj.get("scope") or {}).get("scope_id") != ExecutionScope.from_cfg(cfg).scope_id:
            return "other_scope"
        rows = obj.get("accepted") or []
    else:
        if not isinstance(obj, list):
            return "malformed"
        rows = obj
    for r in rows:
        if not isinstance(r, dict) or r.get("data_version") != version:
            return "other_data_version"
        try:
            spec = validate_factor(str(r.get("expression") or ""))
        except FactorRejected:
            return f"invalid_factor:{r.get('name')}"
        if r.get("factor_id") != spec.factor_id:
            return f"factor_id:{r.get('name')}"
        if quarantine_reason(cfg, str(r.get("name") or ""), spec.expression):
            return f"quarantined:{r.get('name')}"
    return None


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


def manifest_digest(manifest: dict[str, Any]) -> str:
    """Identity of a manifest; a repaired export only changes its creation time."""
    return hashlib.sha256(_bytes({k: v for k, v in manifest.items() if k != "created_at"})).hexdigest()


def _lineage(cfg: dict[str, Any], parent: str | None) -> list[str]:
    out: list[str] = []
    while parent and parent not in out and len(out) < LINEAGE_KEEP:
        out.append(parent)
        try:
            parent = open_release(cfg, parent).manifest.get("parent")
        except (OSError, ValueError, PublishError):
            break
    return out


def _commit_row(cfg: dict[str, Any], path: Path, seq: int) -> dict[str, Any]:
    man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    meta = json.loads((path / "pred_latest.meta.json").read_text(encoding="utf-8"))
    return {"seq": seq, "snapshot_id": man["snapshot_id"], "release_id": man["release_id"], "asof": man["asof"],
            "manifest_sha256": manifest_digest(man), "lineage": _lineage(cfg, meta.get("parent_release_id"))}


def _read_order(root: Path) -> dict[str, Any]:
    try:
        o = json.loads((root / ORDER).read_text(encoding="utf-8"))
        if o["protocol"] == ORDER_PROTOCOL and o["epoch"] and all(
                isinstance(c["seq"], int) and c["snapshot_id"] for c in o["commits"]):
            return o
    except (OSError, ValueError, KeyError, TypeError):
        pass
    # Consumers never compare numbers across epochs.
    return {"protocol": ORDER_PROTOCOL, "epoch": uuid.uuid4().hex, "commits": []}


def _record_order(cfg: dict[str, Any], root: Path, final: Path) -> None:
    """Number this commit before the pointer moves; callers hold the export lock."""
    o = _read_order(root)
    commits = list(o["commits"])
    try:
        cur = json.loads((root / "CURRENT.json").read_text(encoding="utf-8")).get("snapshot_id")
    except (OSError, ValueError, AttributeError):
        cur = None
    if cur:
        at = next((i for i in range(len(commits) - 1, -1, -1) if commits[i]["snapshot_id"] == cur), None)
        if at is not None:
            commits = commits[: at + 1]  # later rows never reached the pointer
        elif cur != final.name:
            try:
                verify_snapshot(root / cur)
                commits.append(_commit_row(cfg, root / cur, (commits[-1]["seq"] if commits else 0) + 1))
            except (OSError, ValueError, KeyError, PublishError):
                pass
    if not commits or commits[-1]["snapshot_id"] != final.name:
        commits.append(_commit_row(cfg, final, (commits[-1]["seq"] if commits else 0) + 1))
    new = {**o, "commits": commits[-ORDER_KEEP:]}
    if new != o or not (root / ORDER).is_file():
        _atomic_bytes(root / ORDER, _bytes(new))


def export_snapshot(cfg: dict[str, Any], *, expect_release: str | None = None) -> dict[str, Any]:
    from app.services.production.factor_contract import FactorRejected, validate_factor
    from app.services.production.factor_promote import load_promoted, quarantined_factors

    rel = open_current(cfg)
    if rel is None:
        raise PublishError("no current release to export")
    if expect_release and rel.release_id != expect_release:
        raise StaleBase(f"current release is {rel.release_id}; not exporting {expect_release}")
    rel.verify()
    ev_path = Path(cfg["paths"]["report_dir"]) / "latest_eval.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.is_file() else {}
    if (ev.get("identity") or {}).get("release_id") != rel.release_id:
        raise PublishError(f"latest_eval is not bound to release {rel.release_id}")
    day = _day_scores(cfg, rel)
    _check_eval(rel, ev, day)
    files: dict[str, bytes] = {
        "pred_latest.meta.json": _bytes({k: v for k, v in rel.meta.items() if k not in ("signal_path", "model_dir")}),
        "pred_latest_day.json": _bytes(day),
        "latest_eval.json": _bytes(ev),
    }
    missing, omitted, sources = [], {}, {}
    for name, (base, fn) in OPTIONAL.items():
        p = Path(cfg["paths"][base]) / fn
        if not p.is_file():
            missing.append(name)
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            obj, why = None, "unreadable"
        else:
            why = _optional_problem(cfg, rel, name, obj)
        if why:
            missing.append(name)
            omitted[name] = why
            continue
        files[name] = _bytes(obj)
        sources[name] = {"data_version": rel.meta.get("data_version"),
                         "usage": "weekly_summary" if name == "weekly_report.json" else "research_factor_screen"}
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
    from app.services.production.factor_promote import factor_states

    # Consumers recompute the id from release and file hashes only, so omissions live in a file.
    files["factor_registry.json"] = _bytes({"factors": registry, "usage": "supporting_evidence",
                                            "states": factor_states(cfg, rel.meta), "omitted_optional": omitted})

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
                            "files": listing, "missing_optional": missing, "omitted_optional": omitted,
                            "optional_sources": sources,
                            "provenance": {"container": rel.release_id, "scores_owner": day["scores_release_id"],
                                           "report": {k: ev["identity"].get(k) for k in (
                                               "release_id", "score_kind", "evaluation_protocol",
                                               "evaluation_data_version", "scope_id")}}}
                _write(tmp / "manifest.json", _bytes(manifest))
                _fsync_dir(tmp)
                os.replace(tmp, final)
                _fsync_dir(root)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        _record_order(cfg, root, final)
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
            "missing_optional": missing, "omitted_optional": omitted}


def status(cfg: dict[str, Any]) -> dict[str, Any]:
    ptr = export_root(cfg) / "CURRENT.json"
    try:
        cur = json.loads(ptr.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"snapshot_id": None, "release_id": None, "reason": "no_snapshot"}
    except (OSError, ValueError):
        return {"snapshot_id": None, "release_id": None, "reason": "unreadable_pointer"}
    out = dict(cur)
    try:
        m = json.loads((export_root(cfg) / str(cur["snapshot_id"]) / "manifest.json").read_text(encoding="utf-8"))
        o = _read_order(export_root(cfg))
        seq = next((c["seq"] for c in reversed(o["commits"]) if c["snapshot_id"] == cur["snapshot_id"]), None)
        out.update(model_version=m.get("model_version"), export_seq=seq,
                   export_epoch=o["epoch"] if seq is not None else None)
        out.update(created_at=m.get("created_at"), missing_optional=m.get("missing_optional") or [],
                   omitted_optional=m.get("omitted_optional") or {})
    except (OSError, ValueError, KeyError):
        out["reason"] = "unreadable_manifest"
    return out
