"""Single write boundary for the live signal.

Every publish writes one immutable release directory, then switches the atomic
``CURRENT.json`` pointer. A release carries the *official* forward view: for
each date, the cross-section that was first published for it. Later releases
only append dates after the last official one; their recomputed history stays
in the release's own ``pred.pkl`` as replay and never rewrites what was already
published. The legacy ``pred_latest*`` files are mirrors of the current release
for readers outside this process.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import pickle
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

import pandas as pd

FORMAT = "studio_release_v1"
RELEASES_DIR = "releases"
CURRENT_FILE = "CURRENT.json"
LOCK_FILE = ".publish.lock"
RECEIPTS = "receipts.jsonl"
PRED = "pred.pkl"
OFFICIAL = "official.pkl"
OFFICIAL_TRADEABLE = "official_tradeable.pkl"
LEDGER = "ledger_dates.json"
META = "meta.json"
MANIFEST = "manifest.json"
PAYLOAD = (PRED, OFFICIAL, OFFICIAL_TRADEABLE)
MIRRORS = {OFFICIAL: "pred_latest.pkl", OFFICIAL_TRADEABLE: "pred_tradeable.pkl", META: "pred_latest.meta.json"}
ANY_BASE: Any = object()


class PublishError(RuntimeError):
    """The live signal was left on its previous release."""


class AdmissionRefused(PublishError):
    """A formal release lacks valid data admission for its batch."""


class StaleBase(PublishError):
    """Another release became current after this job read its base."""


def _signal_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["signal_dir"])


def releases_root(cfg: dict[str, Any]) -> Path:
    return _signal_dir(cfg) / RELEASES_DIR


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_copy(src: Path, dst: Path) -> None:
    tmp = dst.with_name(f".{dst.name}.tmp-{os.getpid()}")
    shutil.copyfile(src, tmp)
    with tmp.open("rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def _day(x: Any) -> str:
    return str(pd.Timestamp(x).date())


def clock() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def section_digest(rows: pd.DataFrame) -> str:
    """Content digest of one cross-section, independent of pickle layout."""
    s = rows["score"].sort_index()
    h = hashlib.sha256()
    for (_, i), v in zip(s.index, s.to_numpy(dtype="float64")):
        h.update(f"{i}={v:.10g};".encode())
    return h.hexdigest()[:20]


def release_bundle(meta: dict[str, Any], models: str | None = None) -> str:
    body = {"models": models if models is not None else meta.get("model_version"),
            "weights": meta.get("ensemble_weights"), "norm": meta.get("ensemble_norm"),
            "ema": meta.get("ensemble_ema_span")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16]


def official_days(cfg: dict[str, Any], rel: Release, days: list[str], *, name: str = OFFICIAL,
                  official: pd.DataFrame | None = None) -> dict[str, dict[str, Any]]:
    """Who published each official session and when it became usable.

    A day without a known owner release gets ``problem``; the container release
    is never substituted as its owner.
    """
    try:
        ledger = rel.ledger()
    except (OSError, ValueError):
        return {d: {"session": d, "problem": "ledger_unreadable"} for d in days}
    official = rel.load(name) if official is None else official
    owners: dict[str, Release | None] = {}
    out: dict[str, dict[str, Any]] = {}
    for d in days:
        oid = ledger.get(d)
        row: dict[str, Any] = {"session": d, "container": rel.release_id, "owner": oid}
        out[d] = row
        if not oid:
            row["problem"] = "owner_missing"
            continue
        if oid not in owners:
            try:
                owners[oid] = rel if oid == rel.release_id else open_release(cfg, oid)
            except (PublishError, ValueError):
                owners[oid] = None
        o = owners[oid]
        if o is None:
            row["problem"] = "owner_unknown"
            continue
        m, man = o.meta, o.manifest
        rows = _rows_on(official, [d])
        row.update({k: m.get(k) for k in ("model_version", "data_version", "label_id", "generated_at",
                                          "published_at", "effective_from")})
        row["data_quality"] = (m.get("data_admission") or {}).get("status")
        if (man.get("admission") or {}).get("forward_eligible") is False:
            row["forward_eligible"] = False
        row.update(weights=m.get("ensemble_weights"), bundle=release_bundle(m), producer=man.get("producer"),
                   digest=section_digest(rows) if len(rows) else None, n=int(len(rows)))
        recorded = (man.get("day_digests") or {}).get(d) if name == OFFICIAL else None
        if man.get("legacy_replay"):
            row["problem"] = "legacy_unverified"
        elif not man.get("parent"):
            row["problem"] = "genesis_unverified"
        elif d != man.get("official", {}).get("last_new"):
            row["problem"] = "backfilled"
        elif not m.get("published_at") or not m.get("effective_from"):
            row["problem"] = "timestamp_missing"
        elif rows.empty:
            row["problem"] = "section_missing"
        elif recorded and recorded != row["digest"]:
            row["problem"] = "section_altered"
    return out


def current_release_id(cfg: dict[str, Any]) -> str | None:
    p = _signal_dir(cfg) / CURRENT_FILE
    if not p.is_file():
        return None
    rid = (json.loads(p.read_text(encoding="utf-8")) or {}).get("release_id")
    return str(rid) if rid else None


@dataclass(frozen=True)
class Release:
    release_id: str
    path: Path
    meta: dict[str, Any]
    manifest: dict[str, Any]

    def load(self, name: str = OFFICIAL) -> pd.DataFrame:
        with (self.path / name).open("rb") as f:
            return pickle.load(f)

    def ledger(self) -> dict[str, str]:
        return json.loads((self.path / LEDGER).read_text(encoding="utf-8"))

    def verify(self) -> None:
        for name, info in (self.manifest.get("files") or {}).items():
            p = self.path / name
            if not p.is_file():
                raise PublishError(f"release {self.release_id}: missing {name}")
            if p.stat().st_size != info["size"] or _sha256(p) != info["sha256"]:
                raise PublishError(f"release {self.release_id}: {name} does not match manifest")


def open_release(cfg: dict[str, Any], release_id: str, *, verify: bool = False) -> Release:
    path = releases_root(cfg) / release_id
    try:
        manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
        meta = json.loads((path / META).read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise PublishError(f"release {release_id} is incomplete: {e}") from e
    if manifest.get("format") != FORMAT or manifest.get("release_id") != release_id:
        raise PublishError(f"release {release_id}: unexpected manifest")
    rel = Release(release_id, path, meta, manifest)
    if verify:
        rel.verify()
    return rel


def open_current(cfg: dict[str, Any]) -> Release | None:
    rid = current_release_id(cfg)
    return open_release(cfg, rid) if rid else None


def provenance_of(row: dict[str, Any]) -> dict[str, Any]:
    """The provenance every page shows for one official session."""
    status = row.get("problem") or "official"
    return {"scores_release_id": row.get("owner"), "scores_status": status, "reference_only": status != "official",
            **{k: row.get(k) for k in ("published_at", "effective_from", "data_version", "data_quality",
                                       "model_version")}}


def day_owner(cfg: dict[str, Any], rel: Release, day: str) -> Release:
    """The release that first published ``day``'s cross-section."""
    owner = rel.ledger().get(_day(day))
    return rel if owner in (None, rel.release_id) else open_release(cfg, owner)


def current_signal_paths(cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve the pointer once so a reader's files all come from one release."""
    rel = open_current(cfg)
    sd = _signal_dir(cfg)
    if rel is None:
        return {"release_id": None, "pred": sd / "pred_latest.pkl", "tradeable": sd / "pred_tradeable.pkl",
                "meta": sd / "pred_latest.meta.json", "replay": sd / "pred_latest.pkl"}
    return {"release_id": rel.release_id, "pred": rel.path / OFFICIAL, "tradeable": rel.path / OFFICIAL_TRADEABLE,
            "meta": rel.path / META, "replay": rel.path / PRED}


def read_current_meta(cfg: dict[str, Any]) -> dict[str, Any]:
    p = current_signal_paths(cfg)["meta"]
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


@contextmanager
def publish_lock(cfg: dict[str, Any], *, timeout: float = 300.0) -> Iterator[None]:
    """One writer at a time; held only for the short commit, never for training."""
    sd = _signal_dir(cfg)
    sd.mkdir(parents=True, exist_ok=True)
    with (sd / LOCK_FILE).open("a+") as fh:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise PublishError(f"publish lock busy for {timeout:.0f}s") from None
                time.sleep(0.2)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _normalize(pred: pd.DataFrame | pd.Series) -> pd.DataFrame:
    if isinstance(pred, pd.Series):
        pred = pred.to_frame(name="score")
    if "score" not in pred.columns:
        raise PublishError("pred needs a 'score' column")
    if not (isinstance(pred.index, pd.MultiIndex) and "datetime" in (pred.index.names or [])):
        raise PublishError("pred needs a (datetime, instrument) MultiIndex")
    if pred.index.duplicated().any():
        raise PublishError("pred has duplicate (datetime, instrument) keys")
    if pred.empty:
        raise PublishError("pred is empty")
    return pred[["score"]].sort_index()


def check_scores(cfg: dict[str, Any], pred: pd.DataFrame, meta: dict[str, Any], *,
                 monitor: bool = True) -> dict[str, Any] | None:
    """Scores entering a release must be finite and cover the expected session."""
    import numpy as np

    from app.services.production.config import ConfigError, coverage_floors

    try:
        coverage_floors(cfg)
    except ConfigError as e:
        raise PublishError(str(e)) from e
    bad = ~np.isfinite(pred["score"].to_numpy(dtype="float64"))
    if bad.any():
        raise PublishError(f"pred has {int(bad.sum())} non-finite scores")
    if "instrument" not in pred.index.names:
        raise PublishError("pred needs an instrument level")
    expected = meta.get("expected_session")
    last = _day(pred.index.get_level_values("datetime").max())
    if expected and last != str(expected):
        raise PublishError(f"pred ends {last}, expected {expected}")
    from app.services.production.universe import ExecutionScope

    scope = meta.get("execution_scope") or {}
    es = ExecutionScope.from_cfg(cfg, pool=scope.get("pool"), tradeable_only=False)
    required = bool((cfg.get("data") or {}).get("require_admission") or (cfg.get("market") or {}).get("require_scope"))
    if not es.verified:
        if required or (scope.get("pool") and scope.get("membership") == "verified"):
            raise PublishError(f"membership unknown on {last}: {es.reason or scope.get('reason')}")
        return None
    day = pred.xs(pd.Timestamp(last), level="datetime")
    names = set(map(str, day.index))
    outside = names - es.members(last, tradeable_only=False)
    if outside:
        raise PublishError(f"{len(outside)} scores on {last} are outside {es.pool}")
    scores = day["score"]
    finite = {str(i) for i, v in scores.items() if np.isfinite(v)}
    from app.services.production.train_ensemble import _coverage_block, enforce_coverage
    from app.services.production.fitted_state import FittedStateError

    pool = _coverage_block(es.members(last, tradeable_only=False), finite, finite)
    board = _coverage_block(es.members(last, tradeable_only=True), finite, finite)
    blend = {"session": last, "union": len(finite), "intersection": pool["intersection"],
             "coverage_loss": 0, "coverage": 1.0, "expected": pool["expected"],
             "pool_coverage": pool["coverage"], "pool": pool, "board": board}
    src = meta.get("blend") if isinstance(meta.get("blend"), dict) else {}
    hints = src.get("nonfinite_members") if isinstance(src.get("nonfinite_members"), list) else []
    try:
        enforce_coverage(cfg, blend, pred, {str(c): "model_nonfinite" for c in hints}, monitor=monitor)
    except FittedStateError as e:
        raise PublishError(str(e)) from e
    return blend.get("coverage_check")


def _dates(pred: pd.DataFrame) -> list[str]:
    return sorted({_day(d) for d in pred.index.get_level_values("datetime").unique()})


def _rows_on(pred: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    if not days:
        return pred.iloc[0:0]
    keep = pd.DatetimeIndex(pd.to_datetime(days))
    return pred[pred.index.get_level_values("datetime").isin(keep)]


def _conflicting_dates(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    a, b = old["score"], new["score"]
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="outer")
    differs = joined["a"].isna() != joined["b"].isna()
    both = joined["a"].notna() & joined["b"].notna()
    differs |= both & ((joined["a"] - joined["b"]).abs() > 1e-9)
    bad = differs.groupby(level="datetime").any()
    return sorted(_day(d) for d in bad[bad].index)


def extend_official(
    official: pd.DataFrame | None, ledger: dict[str, str] | None, pred: pd.DataFrame, release_id: str
) -> tuple[pd.DataFrame, dict[str, str], dict[str, Any]]:
    """Append only dates after the last official date; report how replay differs."""
    pred_dates = _dates(pred)
    if official is None or not ledger:
        return pred, {d: release_id for d in pred_dates}, {
            "new_dates": len(pred_dates), "first_new": pred_dates[0], "last_new": pred_dates[-1],
            "conflicting_dates": 0, "identical_dates": 0, "replay_only_dates": 0}
    last = max(ledger)
    new = [d for d in pred_dates if d > last]
    overlap = [d for d in pred_dates if d <= last and d in ledger]
    conflicts = _conflicting_dates(_rows_on(official, overlap), _rows_on(pred, overlap)) if overlap else []
    out = pd.concat([official, _rows_on(pred, new)]).sort_index() if new else official
    report = {
        "new_dates": len(new),
        "first_new": new[0] if new else None,
        "last_new": new[-1] if new else None,
        "conflicting_dates": len(conflicts),
        "conflict_range": [conflicts[0], conflicts[-1]] if conflicts else None,
        "identical_dates": len(overlap) - len(conflicts),
        "replay_only_dates": len([d for d in pred_dates if d <= last and d not in ledger]),
    }
    return out, {**ledger, **{d: release_id for d in new}}, report


def _new_release_id(producer: str) -> str:
    tag = "".join(c if c.isalnum() else "-" for c in producer.lower())[:32]
    return f"{datetime.now().strftime('%Y%m%dT%H%M%S%f')}-{tag}-{os.getpid()}"


def _write_release(
    root: Path,
    release_id: str,
    *,
    payload: dict[str, Callable[[Path], None]],
    ledger: dict[str, str],
    meta: dict[str, Any],
    manifest_extra: dict[str, Any],
) -> Path:
    tmp = root / f".tmp-{release_id}"
    tmp.mkdir(parents=True)
    try:
        for name, write in payload.items():
            write(tmp / name)
        (tmp / LEDGER).write_text(json.dumps(ledger, sort_keys=True), encoding="utf-8")
        (tmp / META).write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        files = {}
        for name in (*payload, LEDGER, META):
            p = tmp / name
            with p.open("rb") as f:
                os.fsync(f.fileno())
            files[name] = {"size": p.stat().st_size, "sha256": _sha256(p)}
        manifest = {"format": FORMAT, "release_id": release_id, "files": files, **manifest_extra}
        (tmp / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        _fsync_dir(tmp)
        final = root / release_id
        os.replace(tmp, final)
        _fsync_dir(root)
        return final
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _pickle_writer(obj: Any) -> Callable[[Path], None]:
    def _w(path: Path) -> None:
        with path.open("wb") as f:
            pickle.dump(obj, f)
    return _w


def _copy_writer(src: Path) -> Callable[[Path], None]:
    return lambda path: shutil.copyfile(src, path)


def _set_current(cfg: dict[str, Any], release_id: str, parent: str | None, producer: str) -> None:
    body = {"release_id": release_id, "parent": parent, "producer": producer,
            "switched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    _atomic_bytes(_signal_dir(cfg) / CURRENT_FILE, json.dumps(body, indent=2).encode("utf-8"))
    _fsync_dir(_signal_dir(cfg))


def refresh_mirrors(cfg: dict[str, Any], release: Release | None = None) -> list[str]:
    rel = release or open_current(cfg)
    if rel is None:
        return []
    sd = _signal_dir(cfg)
    for src, dst in MIRRORS.items():
        _atomic_copy(rel.path / src, sd / dst)
    return list(MIRRORS.values())


_MIRROR_HASH: dict[str, tuple[tuple, str]] = {}


def _mirror_sha(path: Path) -> str:
    """Hash a mirror once per file identity so status polling stays cheap."""
    st = path.stat()
    key = (st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    hit = _MIRROR_HASH.get(str(path))
    if hit and hit[0] == key:
        return hit[1]
    digest = _sha256(path)
    _MIRROR_HASH[str(path)] = (key, digest)
    return digest


def mirrors_in_sync(cfg: dict[str, Any]) -> tuple[bool, list[str]]:
    rel = open_current(cfg)
    if rel is None:
        return True, []
    sd = _signal_dir(cfg)
    files = rel.manifest.get("files") or {}
    stale = [dst for src, dst in MIRRORS.items()
             if not (sd / dst).is_file() or _mirror_sha(sd / dst) != files.get(src, {}).get("sha256")]
    return not stale, stale


def _append_receipt(cfg: dict[str, Any], receipt: dict[str, Any]) -> None:
    with (releases_root(cfg) / RECEIPTS).open("a", encoding="utf-8") as f:
        f.write(json.dumps(receipt, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _accepted_version(meta: dict[str, Any]) -> dict[str, Any]:
    ver = (meta.get("gate_report") or {}).get("version") if isinstance(meta.get("gate_report"), dict) else None
    adm = meta.get("data_admission")
    proof = adm.get("proof_id") if isinstance(adm, dict) else None
    return {**({"acceptance_version": ver} if ver else {}), **({"admission_proof": proof} if proof else {})}


def recover_receipts(cfg: dict[str, Any]) -> list[str]:
    """Append receipts missing for committed releases on the current lineage."""
    with publish_lock(cfg):
        log = releases_root(cfg) / RECEIPTS
        seen = set()
        if log.is_file():
            for line in log.read_text(encoding="utf-8").splitlines():
                try:
                    seen.add(json.loads(line)["release_id"])
                except (ValueError, KeyError):
                    continue
        missing, cur = [], current_release_id(cfg)
        while cur and cur not in seen and cur not in missing:
            missing.append(cur)
            cur = open_release(cfg, cur).manifest.get("parent")
        for rid in reversed(missing):
            r = open_release(cfg, rid)
            _append_receipt(cfg, {"release_id": rid, "parent": r.manifest.get("parent"),
                                  "producer": r.manifest.get("producer"), "published_at": r.meta.get("published_at"),
                                  "job_run_id": r.meta.get("job_run_id"), "data_version": r.meta.get("data_version"),
                                  "asof": r.meta.get("asof"), "path": str(r.path), "recovered": True,
                                  **_accepted_version(r.meta)})
        return missing


def resume_release(cfg: dict[str, Any], *, producer: str, run_id: str, used: str | None,
                   session: str) -> dict[str, Any] | None:
    """The live release this same run already committed for this data, models and session."""
    rel = open_current(cfg)
    if rel is None or not run_id or not used:
        return None
    man = rel.manifest
    if man.get("producer") != producer or man.get("job_run_id") != run_id or man.get("data_version") != used \
            or rel.meta.get("release_asof") != session \
            or man.get("model_version") != model_version(_signal_dir(cfg) / "models"):
        return None
    rel.verify()
    check_scores(cfg, _normalize(rel.load(PRED)), rel.meta)
    recover_receipts(cfg)
    with publish_lock(cfg):
        if current_release_id(cfg) != rel.release_id:
            raise StaleBase(f"current release changed while resuming {rel.release_id}")
        if not mirrors_in_sync(cfg)[0]:
            refresh_mirrors(cfg, rel)
        rows = [json.loads(x) for x in (releases_root(cfg) / RECEIPTS).read_text(encoding="utf-8").splitlines()]
    receipt = next((r for r in reversed(rows) if r.get("release_id") == rel.release_id), None)
    if receipt is None:
        raise PublishError(f"release {rel.release_id} has no receipt to resume from")
    return {**rel.meta, "receipt": receipt, "resumed": True}


def _bootstrap_legacy(cfg: dict[str, Any]) -> str | None:
    """Adopt the pre-release live files byte-for-byte as the genesis release."""
    sd = _signal_dir(cfg)
    pred_p, trade_p, meta_p = sd / "pred_latest.pkl", sd / "pred_tradeable.pkl", sd / "pred_latest.meta.json"
    if not pred_p.is_file():
        return None
    with pred_p.open("rb") as f:
        pred = _normalize(pickle.load(f))
    if trade_p.is_file():
        trade_writer = _copy_writer(trade_p)
    else:
        from app.services.production.universe import filter_pred_tradeable

        trade_writer = _pickle_writer(filter_pred_tradeable(pred, cfg))
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    rid = _new_release_id("legacy_import")
    dates = _dates(pred)
    meta = {**meta, "release_id": rid, "parent_release_id": None, "producer": "legacy_import",
            "legacy_replay": True, "legacy_published_at": meta.get("published_at"), "effective_from": None, "official": {"first_date": dates[0], "last_date": dates[-1], "n_dates": len(dates)}}
    root = releases_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    _write_release(
        root, rid,
        payload={PRED: _copy_writer(pred_p), OFFICIAL: _copy_writer(pred_p), OFFICIAL_TRADEABLE: trade_writer},
        ledger={d: rid for d in dates}, meta=meta,
        manifest_extra={"producer": "legacy_import", "parent": None,
                        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "official": meta["official"],
                        "legacy_replay": True, "note": "history before releases is model replay, not a forward record",
                        "admission": {"purpose": "legacy_import", "forward_eligible": False,
                                      "source": pred_p.name, "source_sha256": _sha256(pred_p)}},
    )
    _set_current(cfg, rid, None, "legacy_import")
    refresh_mirrors(cfg, open_release(cfg, rid))
    _append_receipt(cfg, {"release_id": rid, "producer": "legacy_import", "parent": None,
                          "published_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "ledger": meta["official"]})
    return rid


def ensure_bootstrapped(cfg: dict[str, Any]) -> str | None:
    with publish_lock(cfg):
        return current_release_id(cfg) or _bootstrap_legacy(cfg)


def data_version(cfg: dict[str, Any]) -> str | None:
    """Content digest of the provider in use."""
    from app.services.production import provider_version as pv

    paths = cfg.get("paths") or {}
    uri = paths.get("provider_uri")
    if not uri or isinstance(uri, dict):
        return None
    pinned = os.environ.get(pv.PIN_ENV)
    if pinned and os.environ.get(pv.VERSION_ENV) and str(Path(uri).resolve()) == pinned:
        return os.environ[pv.VERSION_ENV]
    return pv.content_version(uri, paths.get("state_dir"))


def data_label(cfg: dict[str, Any]) -> str | None:
    """Display-only release tag and calendar end of the provider in use."""
    paths = cfg.get("paths") or {}
    uri = paths.get("provider_uri")
    if not uri:
        return None
    try:
        days = (Path(uri) / "calendars" / "day.txt").read_text(encoding="utf-8").split()
    except OSError:
        return None
    if not days:
        return None
    end, tag = days[-1], "untagged"
    if not paths.get("qlib_root"):
        return f"{tag}@{end}"
    status = Path(paths["qlib_root"]) / ".qlib" / "update_state" / "data_update_status.json"
    try:
        st = json.loads(status.read_text(encoding="utf-8"))
        if st.get("calendar_end") == end and st.get("tag"):
            tag = str(st["tag"])
    except (OSError, ValueError, AttributeError):
        pass
    return f"{tag}@{end}"


def label_id(label: dict[str, Any] | None) -> str | None:
    expr = str((label or {}).get("expression") or "")
    if not expr:
        return None
    digest = hashlib.sha256("".join(expr.split()).encode("utf-8")).hexdigest()[:12]
    return f"{(label or {}).get('name') or 'label'}:{digest}"


def effective_from(cfg: dict[str, Any], published_at: str, signal_cutoff: str) -> str:
    """First session after the signal cutoff whose open is still ahead of publication."""
    from datetime import timedelta

    from app.services.production.time_contract import exchange_calendar

    days: list[str] = list(exchange_calendar(cfg)[0])
    uri = (cfg.get("paths") or {}).get("provider_uri")
    if uri:
        for name in ("day.txt", "day_future.txt"):
            f = Path(uri) / "calendars" / name
            if f.is_file():
                days.extend(f.read_text(encoding="utf-8").split())
    now = datetime.strptime(published_at, "%Y-%m-%d %H:%M:%S")
    floor = max(signal_cutoff, (now - timedelta(days=1)).strftime("%Y-%m-%d"))
    for d in sorted(set(days)):
        if d > signal_cutoff and f"{d} 09:30:00" > published_at:
            return f"{d} 09:30:00"
    d = datetime.strptime(max([floor, *days[-1:]]), "%Y-%m-%d") + timedelta(days=1)
    while d.weekday() >= 5 or f"{d:%Y-%m-%d} 09:30:00" <= published_at:
        d += timedelta(days=1)
    return f"{d:%Y-%m-%d} 09:30:00"


def history_classes(cfg: dict[str, Any], rel: Release) -> dict[str, int]:
    """Count official dates by the evidence behind them."""
    uri = (cfg.get("paths") or {}).get("provider_uri")
    cal = Path(uri) / "calendars" / "day.txt" if uri else None
    days = cal.read_text(encoding="utf-8").split() if cal is not None and cal.is_file() else []
    nxt = dict(zip(days[:-1], days[1:]))
    owners: dict[str, dict[str, Any]] = {}
    out = {"forward_published": 0, "legacy_unverified": 0, "research_replay": 0}
    for d, owner in rel.ledger().items():
        if owner not in owners:
            try:
                owners[owner] = json.loads((releases_root(cfg) / owner / MANIFEST).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                owners[owner] = {}
        m = owners[owner]
        ts = m.get("created_at")
        if not ts or m.get("legacy_replay") or not m.get("parent"):
            out["legacy_unverified"] += 1
        elif d != (m.get("official") or {}).get("last_new") or (
                d in nxt and max(ts, m.get("effective_from") or "") > f"{nxt[d]} 14:45:00"):
            out["research_replay"] += 1
        else:
            out["forward_published"] += 1
    return out


def model_version(model_dir: Path) -> str | None:
    """Identity of the fitted members and processors, independent of weights or day."""
    mdir = Path(model_dir)
    man = mdir / "manifest.json"
    if man.is_file():
        m = json.loads(man.read_text(encoding="utf-8")) or {}
        body = f"{m.get('members_digest')}|{m.get('fitted_fingerprint')}"
    else:
        members = sorted(mdir.glob("*.pkl")) if mdir.is_dir() else []
        if not members:
            return None
        body = "|".join(f"{x.name}:{_sha256(x)}" for x in members)
    return "m1-" + hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def _models_ref(cfg: dict[str, Any], meta: dict[str, Any], model_dir: Path | None = None) -> dict[str, Any]:
    mdir = Path(model_dir) if model_dir is not None else _signal_dir(cfg) / "models"
    man = mdir / "manifest.json"
    fitted = meta.get("fitted_state") or {}
    m = (json.loads(man.read_text(encoding="utf-8")) or {}) if man.is_file() else {}
    digest = m.get("members_digest")
    if fitted.get("mode") == "pinned" and digest != fitted.get("members_digest"):
        raise PublishError(f"signal models {fitted.get('members_digest')} do not match {mdir} ({digest})")
    return {"fitted_state": meta.get("fitted_state"),
            "members_digest": digest,
            "models_manifest_sha256": _sha256(man) if man.is_file() else None,
            "model_version": model_version(mdir),
            "trained_at": m.get("created_at") or meta.get("trained_at"),
            "model_data_cutoff": m.get("model_data_cutoff") or meta.get("model_data_cutoff")}


def _admit(cfg: dict[str, Any], meta: dict[str, Any], producer: str, used: str | None,
           session: str) -> dict[str, Any]:
    from app.services.production import admission

    try:
        return admission.verify_for(cfg, meta, producer=producer, used=used, session=session)
    except admission.AdmissionError as e:
        raise AdmissionRefused(str(e)) from e


def _check_approval(cfg: dict[str, Any], meta: dict[str, Any], producer: str, cur: str | None) -> None:
    """An approval release must belong to an approval in progress."""
    from app.services.production import candidates

    gate = meta.get("gate_report") if isinstance(meta.get("gate_report"), dict) else {}
    try:
        c = candidates.open_candidate(cfg, str(gate.get("candidate_id") or ""))
    except (PublishError, OSError, ValueError, KeyError) as e:
        raise AdmissionRefused("data_admission_refused:approval_unknown") from e
    intent = c["state"].get("approval_intent") or {}
    if (producer != f"approve_{c['manifest'].get('source')}" or not gate.get("version")
            or intent.get("acceptance_version") != gate["version"] or intent.get("previous_release") != cur
            or intent.get("approver") != meta.get("approved_by")):
        raise AdmissionRefused("data_admission_refused:approval_not_in_progress")
    from app.services.production.version_identity import promotion_problem

    why = promotion_problem(meta.get("input_data_version"), open_release(cfg, cur).meta if cur else {})
    if why:
        raise AdmissionRefused(f"data_admission_refused:{why}")


def _proof_used(cfg: dict[str, Any], cur: str | None, adm: dict[str, Any]) -> bool:
    seen = set()
    while cur and cur not in seen:
        seen.add(cur)
        man = open_release(cfg, cur).manifest
        if (man.get("admission") or {}).get("proof_id") == adm["proof_id"]:
            return True
        if str(man.get("created_at") or "") < adm["checked_at"]:
            return False
        cur = man.get("parent")
    return False


@dataclass(frozen=True)
class _Restore:
    release: Release
    operator: str


def _check_restore(cfg: dict[str, Any], r: _Restore, cur: str | None, models: dict[str, Any]) -> None:
    old = r.release
    at, seen = cur, set()
    while at and at != old.release_id and at not in seen:
        seen.add(at)
        at = open_release(cfg, at).manifest.get("parent")
    if at != old.release_id:
        raise AdmissionRefused("restore_refused: release is not in the live lineage")
    want = (old.manifest.get("models") or {}).get("model_version")
    if want != models["model_version"]:
        raise AdmissionRefused(f"restore_refused: models {models['model_version']} differ from {want}")


def publish_release(
    cfg: dict[str, Any],
    pred: pd.DataFrame | pd.Series,
    meta: dict[str, Any],
    *,
    producer: str,
    base: Any = ANY_BASE,
    pre_commit: Callable[[], Callable[[], None] | None] | None = None,
    model_dir: Path | None = None,
    _restore: _Restore | None = None,
) -> dict[str, Any]:
    """Write a release and make it current; the only way to change the live signal.

    ``base`` is the release id the job started from; if another release became
    current meanwhile the publish is refused. ``pre_commit`` runs under the lock
    after that check (e.g. swapping the model dir) and may return an undo used if
    the pointer switch then fails. ``model_dir`` is the directory ``pre_commit``
    is about to swap in, so the manifest references the models behind this signal.
    """
    from app.services.production.universe import filter_pred_tradeable

    pred = _normalize(pred)
    # A restore re-serves an already published release; today's anomalies do not apply to it.
    coverage = check_scores(cfg, pred, meta, monitor=not isinstance(_restore, _Restore))
    if coverage is not None:
        meta = {**meta, "coverage_check": coverage}
    elif "coverage_check" in meta and _restore is None:
        meta = {k: v for k, v in meta.items() if k != "coverage_check"}
    from app.services.production.provider_version import check_pin

    try:
        check_pin(cfg)
    except RuntimeError as e:
        raise PublishError(str(e)) from e
    used = data_version(cfg)
    if meta.get("input_data_version") and meta["input_data_version"] != used:
        raise PublishError(f"signal was computed on {meta['input_data_version']}, provider is {used}")
    from app.services.production import admission

    formal = admission.required(cfg)
    if _restore is not None and not isinstance(_restore, _Restore):
        raise AdmissionRefused("restore_refused: invalid restore")
    adm = meta.get("data_admission") or {}
    if not isinstance(adm, dict):
        raise AdmissionRefused("data_admission_refused:missing")
    if adm.get("status") == "blocked" or adm.get("blocked"):
        raise AdmissionRefused(f"data admission blocked: {','.join(map(str, adm.get('blocked') or []))}")
    admitted = adm.get("data_version")
    if admitted and admitted != used:
        raise PublishError(f"admission version {admitted} != provider {used}")
    session = _day(pred.index.get_level_values("datetime").max())
    if formal and _restore is None:
        _admit(cfg, meta, producer, used, session)
    root = releases_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    if current_release_id(cfg):
        try:
            recover_receipts(cfg)
        except (OSError, PublishError, ValueError):
            pass
    with publish_lock(cfg):
        cur = current_release_id(cfg)
        if base is not ANY_BASE and base != cur:
            raise StaleBase(f"current release is {cur}, job started from {base}; refusing to overwrite")
        gate: dict[str, Any] = {}
        if formal and _restore is not None:
            _check_restore(cfg, _restore, cur, _models_ref(cfg, meta, model_dir))
            gate = {"purpose": "restore", "forward_eligible": False, "restored_from": _restore.release.release_id}
        elif formal:
            try:
                check_pin(cfg)
            except RuntimeError as e:
                raise AdmissionRefused(str(e)) from e
            proof = _admit(cfg, meta, producer, data_version(cfg), session)
            if _proof_used(cfg, cur, proof):
                raise AdmissionRefused("data_admission_refused:proof_reused")
            if proof["purpose"] == "approval":
                _check_approval(cfg, meta, producer, cur)
            meta = {**meta, "data_admission": proof}
            gate = {k: proof[k] for k in ("purpose", "proof_id", "proof_sha256", "static_digest", "status",
                                          "forward_eligible")}
        cur = cur or _bootstrap_legacy(cfg)
        prev = open_release(cfg, cur) if cur else None
        rid = _new_release_id(producer)
        official, ledger, report = extend_official(
            prev.load(OFFICIAL) if prev else None, prev.ledger() if prev else None, pred, rid
        )
        if formal and _restore is not None and report["new_dates"]:
            raise AdmissionRefused("restore_refused: a restored release cannot add official sessions")
        from app.services.production.universe import ExecutionScope

        scope = ExecutionScope.from_cfg(cfg)
        tradeable = scope.restrict(official) if scope.verified and not scope.unknown_on(max(ledger)) \
            else filter_pred_tradeable(official, cfg)
        replay_dates = _dates(pred)
        now = clock()
        models = _models_ref(cfg, meta, model_dir)
        contract = {
            "model_version": models["model_version"],
            "data_version": used,
            "data_label": data_label(cfg),
            "job_run_id": os.environ.get("QLIB_JOB_RUN_ID"),
            "label_id": label_id(meta.get("label") or cfg.get("label")),
            "trained_at": models["trained_at"],
            "model_data_cutoff": models["model_data_cutoff"],
            "signal_data_cutoff": replay_dates[-1],
            "generated_at": str(meta.get("generated_at") or now),
            "effective_from": effective_from(cfg, now, max(ledger)),
            "gate_report": meta.get("gate_report"),
        }
        if contract["generated_at"] > now:
            raise PublishError(f"signal generated_at {contract['generated_at']} is after publication {now}")
        rel_meta = {
            **meta,
            **contract,
            "release_id": rid,
            "parent_release_id": cur,
            "producer": producer,
            "published_at": now,
            "asof": max(ledger),
            "release_asof": replay_dates[-1],
            "n_rows": int(len(official)),
            "n_tradeable_rows": int(len(tradeable)),
            "signal_path": str(_signal_dir(cfg) / MIRRORS[OFFICIAL]),
            "official": {"last_date": max(ledger), "n_dates": len(ledger), **report},
        }
        path = _write_release(
            root, rid,
            payload={PRED: _pickle_writer(pred), OFFICIAL: _pickle_writer(official),
                     OFFICIAL_TRADEABLE: _pickle_writer(tradeable)},
            ledger=ledger, meta=rel_meta,
            manifest_extra={"producer": producer, "parent": cur, "created_at": now,
                            "replay_range": [replay_dates[0], replay_dates[-1]], "official": rel_meta["official"],
                            "day_digests": {report["last_new"]: section_digest(_rows_on(official, [report["last_new"]]))}
                            if report.get("last_new") else {},
                            "models": models, **contract, **({"admission": gate} if gate else {})},
        )
        try:
            undo = pre_commit() if pre_commit else None
        except BaseException:
            shutil.rmtree(path, ignore_errors=True)
            raise
        try:
            _set_current(cfg, rid, cur, producer)
        except BaseException:
            if current_release_id(cfg) != rid:
                if undo:
                    undo()
                shutil.rmtree(path, ignore_errors=True)
            raise
        release = open_release(cfg, rid)
        mirror_error = None
        try:
            refresh_mirrors(cfg, release)
        except Exception as e:
            mirror_error = str(e)
        receipt = {"release_id": rid, "parent": cur, "producer": producer, "published_at": now,
                   "job_run_id": contract["job_run_id"], "data_version": used, "asof": rel_meta["asof"],
                   "release_asof": replay_dates[-1],
                   "path": str(path), "official": rel_meta["official"], "mirror_error": mirror_error,
                   **_accepted_version(rel_meta)}
        try:
            _append_receipt(cfg, receipt)
        except OSError as e:
            # The pointer already moved; recover_receipts rebuilds this line from the manifest.
            receipt["receipt_error"] = str(e)
        try:
            keep = int((cfg.get("publication") or {}).get("keep_release_payloads") or 40)
            receipt["pruned"] = prune_releases(cfg, keep=keep)
        except Exception as e:
            receipt["prune_error"] = str(e)
    return {**rel_meta, "receipt": receipt}


PINS = "pins.json"


def pin_release(cfg: dict[str, Any], release_id: str, *, role: str) -> None:
    """Keep a release's payload from pruning (e.g. the gated champion)."""
    p = releases_root(cfg) / PINS
    pins = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    pins[role] = release_id
    _atomic_bytes(p, json.dumps(pins, indent=2, sort_keys=True).encode("utf-8"))


def pinned_ids(cfg: dict[str, Any]) -> set[str]:
    p = releases_root(cfg) / PINS
    return set((json.loads(p.read_text(encoding="utf-8")) or {}).values()) if p.is_file() else set()


def republish(cfg: dict[str, Any], release_id: str, *, producer: str, base: Any = ANY_BASE,
              extra: dict[str, Any] | None = None, operator: str | None = None, **kw) -> dict[str, Any]:
    """Make an older release's model output current again as a *new* release.

    Already published dates keep their official scores; the old release only
    supplies scores for later dates.
    """
    old = open_release(cfg, release_id, verify=True)
    keep = {k: v for k, v in old.meta.items()
            if k not in {"release_id", "parent_release_id", "producer", "published_at", "official",
                         "release_asof", "n_rows", "n_tradeable_rows", "signal_path", "generated_at",
                         "input_data_version", "expected_session", "job_run_id", "data_admission",
                         "execution_scope"}}
    from app.services.production import admission

    keep.pop("restored", None)
    if admission.required(cfg):
        if producer != "restore_champion":
            raise AdmissionRefused(f"restore_refused: unknown purpose {producer}")
        if not (operator or "").strip():
            raise AdmissionRefused("restore_refused: needs a named operator")
        if set(extra or {}) - {"rollback"}:
            raise AdmissionRefused("restore_refused: only rollback facts may be added")
        src = old.meta.get("restored") or {}
        keep["generated_at"] = old.meta.get("generated_at") or old.meta.get("published_at")
        keep["restored"] = {
            "from": release_id, "operator": operator.strip(),
            "published_at": src.get("published_at") or old.meta.get("published_at"),
            "effective_from": src.get("effective_from") or old.meta.get("effective_from"),
            "data_version": src.get("data_version") or old.meta.get("data_version"),
            "data_quality": src.get("data_quality") or (old.meta.get("data_admission") or {}).get("status")
            or "unknown"}
        kw["_restore"] = _Restore(old, operator.strip())
    keep.update(extra or {})
    keep["republished_from"] = release_id
    return publish_release(cfg, old.load(PRED), keep, producer=producer, base=base, **kw)


def release_references(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Releases whose payload other live work still needs, with the reason for each.

    Raises on an unreadable reference so that pruning stops instead of guessing.
    """
    from app.services.production.research_store import candidates_for, root as research_root

    refs: dict[str, list[str]] = {}

    def add(rid: Any, why: str) -> None:
        if rid:
            refs.setdefault(str(rid), []).append(why)

    def read(f: Path) -> dict[str, Any]:
        return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}

    sd = _signal_dir(cfg)
    pins = read(releases_root(cfg) / PINS)
    for role, rid in pins.items():
        add(rid, f"pin:{role}")
    cands = sd / "candidates"
    for d in sorted(cands.iterdir()) if cands.is_dir() else ():
        if not d.is_dir() or d.name.startswith("."):
            continue
        st = read(d / "state.json")
        if not st.get("status"):
            raise PublishError(f"candidate {d.name} has no readable state")
        if st["status"] not in ("shadow", "awaiting_approval", "research_comparison"):
            continue
        tag = f"candidate:{d.name}"
        add(st.get("base_release"), tag)
        add((st.get("long_window") or {}).get("base_release"), tag)
        add((st.get("approval_intent") or {}).get("previous_release"), tag)
        add(st.get("release_id"), tag)
    state = Path(cfg["paths"]["state_dir"]) if cfg["paths"].get("state_dir") else None
    if state is not None:
        champ = state / str((cfg.get("evolution") or {}).get("snapshot_dir") or "champion_snapshot")
        add(read(champ / "snapshot_meta.json").get("release_id"), "champion_snapshot")
        last = read(state / "last_promotion.json")
        if last and not last.get("rollback"):
            add(last.get("previous_release"), "rollback_chain")
            add(last.get("release_id"), "rollback_chain")
        for q in read(state / "ops" / "research_queue.json").values():
            add((q or {}).get("expected_release_id"), "research_queue")
        for f in candidates_for(cfg, "state_dir", "last_weekly_replay.json"):
            rep = read(f)
            add((rep.get("signal") or {}).get("release_id") or rep.get("input_release_id"), "weekly_report")
    runs = research_root(cfg) / "runs"
    for d in sorted(runs.iterdir()) if runs.is_dir() and not cfg.get("research_run") else ():
        if d.is_dir() and not (d / "run.json").is_file():
            add(read(d / "inputs.json").get("release_id"), f"research_run:{d.name}")
    add(read(sd.parent / "snapshots" / "CURRENT.json").get("release_id"), "snapshot")
    return refs


def prune_releases(cfg: dict[str, Any], *, keep: int = 40, protect: tuple[str, ...] = ()) -> list[str]:
    """Drop payload pickles of old releases; manifests, meta and ledgers stay for audit."""
    root = releases_root(cfg)
    if not root.is_dir():
        return []
    cur = current_release_id(cfg)
    rels = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    keep_ids = {p.name for p in rels[-keep:]} | {cur} | set(protect) | set(release_references(cfg))
    pruned = []
    for p in rels:
        if p.name in keep_ids:
            continue
        hit = False
        for name in PAYLOAD:
            if (p / name).exists():
                (p / name).unlink()
                hit = True
        if hit:
            pruned.append(p.name)
    for p in root.glob(".tmp-*"):
        try:
            pid = int(p.name.rsplit("-", 1)[-1])
        except ValueError:
            continue
        from app.services.production.scratch import _pid_alive

        if pid != os.getpid() and not _pid_alive(pid):
            shutil.rmtree(p, ignore_errors=True)
    return pruned


def publication_status(cfg: dict[str, Any], *, verify: bool = True) -> dict[str, Any]:
    rel = open_current(cfg)
    if rel is None:
        return {"ok": False, "release_id": None, "reason": "no_current_release"}
    out: dict[str, Any] = {"release_id": rel.release_id, "producer": rel.manifest.get("producer"),
                           "official": rel.meta.get("official"), "asof": rel.meta.get("asof"),
                           **{k: rel.meta.get(k) for k in ("model_version", "data_version", "label_id",
                                                            "published_at", "effective_from")}}
    try:
        if verify:
            rel.verify()
        out["verified"] = verify
    except PublishError as e:
        out.update({"ok": False, "reason": str(e)})
        return out
    in_sync, stale = mirrors_in_sync(cfg)
    out.update({"ok": in_sync, "mirrors_in_sync": in_sync, "stale_mirrors": stale})
    if not in_sync:
        out["reason"] = f"stale_mirrors:{stale}"
    return out
