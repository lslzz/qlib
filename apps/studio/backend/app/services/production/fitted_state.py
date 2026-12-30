"""Pinned fitted state for a published model directory.

Training saves the fitted ``DatasetH`` (processors fitted, data dropped) the way
``qlib.model.trainer`` does, plus a manifest binding members, feature schema and
ensemble parameters.  Online inference restores that dataset with
``DataHandlerLP.IT_LS`` (as ``qlib.workflow.online.update.RMDLoader``) so new
sessions never re-fit processors or pick up a changed factor definition.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

FORMAT = "studio_fitted_v1"
MANIFEST = "manifest.json"
FITTED_DATASET = "fitted_dataset.pickle"


class FittedStateError(RuntimeError):
    """Model directory cannot be used for inference/publish as-is."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_schema(handler: Any) -> dict[str, Any]:
    fields = getattr(getattr(handler, "data_loader", None), "fields", None)
    if isinstance(fields, dict):
        fields = fields.get("feature")
    if not (isinstance(fields, (list, tuple)) and len(fields) == 2):
        raise FittedStateError(f"cannot read feature fields from {type(handler).__name__}")
    exprs, names = (list(map(str, x)) for x in fields)
    if len(exprs) != len(names):
        raise FittedStateError("feature expressions and names differ in length")
    body = json.dumps({"fields": exprs, "names": names}, ensure_ascii=False)
    return {"names": names, "fields": exprs, "sha256": _sha256_bytes(body.encode("utf-8"))}


def stateful_infer_processors(handler: Any) -> list[str]:
    """Names of inference processors whose output depends on a fit."""
    from qlib.data.dataset.processor import Processor

    out = []
    for p in getattr(handler, "infer_processors", None) or []:
        if not isinstance(p, Processor):
            out.append(f"unbuilt:{p!r}")
        elif type(p).fit is not Processor.fit:
            out.append(type(p).__name__)
    return out


def model_n_features(model: Any) -> int | None:
    """Best-effort input width of a fitted qlib model; None when unknown."""
    inner = getattr(model, "model", None)
    for obj, attr in ((inner, "num_feature"), (inner, "num_features")):
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:
                pass
    for obj in (inner, model):
        for attr in ("n_features_in_", "feature_count_"):
            v = getattr(obj, attr, None)
            if isinstance(v, (int,)) and v > 0:
                return int(v)
        names = getattr(obj, "feature_names_", None)
        if isinstance(names, (list, tuple)) and names:
            return len(names)
    coef = getattr(model, "coef_", None)
    if coef is not None and getattr(coef, "ndim", 0) == 1:
        return int(coef.shape[0])
    return None


def check_member_schema(name: str, model: Any, schema: dict[str, Any]) -> int | None:
    n = model_n_features(model)
    if n is not None and n != len(schema["names"]):
        raise FittedStateError(f"{name}: model expects {n} features, schema has {len(schema['names'])}")
    subs = getattr(model, "sub_features", None)
    if subs:
        known = set(schema["names"])
        missing = sorted({str(c[-1] if isinstance(c, tuple) else c) for s in subs for c in s} - known)
        if missing:
            raise FittedStateError(f"{name}: sub_features not in schema: {missing[:5]}")
    return n


def fitted_fingerprint(dataset: Any) -> str:
    handler = dataset.handler
    body = {
        "handler": f"{type(handler).__module__}.{type(handler).__name__}",
        "schema": feature_schema(handler)["sha256"],
        "infer": pickle.dumps(getattr(handler, "infer_processors", None) or []),
    }
    return _sha256_bytes(pickle.dumps(body))


def members_digest(members: dict[str, dict[str, Any]]) -> str:
    """Identity of the exact member files (name -> sha256) of a model dir."""
    body = json.dumps({k: v.get("sha256") for k, v in sorted(members.items())})
    return _sha256_bytes(body.encode("utf-8"))


def dump_fitted_dataset(dataset: Any) -> bytes:
    """Serialize processors/config only (no data), as qlib's trainer does."""
    dataset.config(dump_all=False, recursive=True)
    return pickle.dumps(dataset)


def write_manifest(
    model_dir: Path,
    *,
    dataset: Any,
    member_features: dict[str, int | None],
    kind: str,
    built: dict[str, Any],
    label: dict[str, Any],
    ensemble: dict[str, Any],
    run_id: str | None,
) -> dict[str, Any]:
    """Write fitted dataset + manifest into ``model_dir`` (members already saved there).

    ``member_features`` maps each trained member to its checked input width
    (see ``check_member_schema``).
    """
    from app.services.production.train_ensemble import _atomic_text, _atomic_write_bytes

    weights = (ensemble or {}).get("weights")
    if weights is not None and set(weights) != set(member_features):
        raise FittedStateError(f"ensemble weights {sorted(weights)} != members {sorted(member_features)}")
    handler = dataset.handler
    schema = feature_schema(handler)
    entries: dict[str, dict[str, Any]] = {}
    for name, n_features in member_features.items():
        path = model_dir / f"{name}.pkl"
        entries[name] = {
            "file": path.name,
            "sha256": sha256_file(path),
            "n_features": n_features,
            "run_id": run_id,
        }
    blob = dump_fitted_dataset(dataset)
    _atomic_write_bytes(model_dir / FITTED_DATASET, blob)
    manifest = {
        "format": FORMAT,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "kind": kind,
        "handler_class": built.get("handler_class"),
        "extra_features": list(built.get("extra_features") or []),
        "extra_feature_ids": dict(built.get("extra_feature_ids") or {}),
        "extra_feature_exprs": dict(built.get("extra_feature_exprs") or {}),
        "instruments": built.get("instruments"),
        "label": label,
        "segments": built.get("segments"),
        "time_contract": built.get("time_contract"),
        "model_data_cutoff": built.get("model_data_cutoff"),
        "feature_schema": schema,
        "stateful_infer_processors": stateful_infer_processors(handler),
        "fitted_fingerprint": fitted_fingerprint(dataset),
        "fitted_dataset": {"file": FITTED_DATASET, "sha256": _sha256_bytes(blob)},
        "members": dict(sorted(entries.items())),
        "members_digest": members_digest(entries),
        "ensemble": ensemble,
    }
    _atomic_text(model_dir / MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def read_manifest(model_dir: Path) -> dict[str, Any] | None:
    path = model_dir / MANIFEST
    if not path.exists():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise FittedStateError(f"unreadable manifest: {e}") from e
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise FittedStateError(f"unsupported manifest format: {manifest.get('format') if isinstance(manifest, dict) else manifest!r}")
    return manifest


def load_members(model_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Load every manifest member after checking its hash; any problem fails the whole set."""
    members = manifest.get("members") or {}
    if not members:
        raise FittedStateError("manifest lists no members")
    on_disk = {p.stem for p in model_dir.glob("*.pkl")}
    extra = sorted(on_disk - set(members))
    if extra:
        raise FittedStateError(f"model files not in manifest: {extra}")
    out: dict[str, Any] = {}
    for name, entry in members.items():
        path = model_dir / entry["file"]
        if not path.exists():
            raise FittedStateError(f"{name}: missing {entry['file']}")
        if sha256_file(path) != entry.get("sha256"):
            raise FittedStateError(f"{name}: sha256 mismatch")
        with path.open("rb") as f:
            out[name] = pickle.load(f)
    return out


def load_fitted_dataset(model_dir: Path, manifest: dict[str, Any], *, start: str, end: str) -> Any:
    """Restore the fitted dataset for ``[start, end]`` without re-fitting processors."""
    from qlib.data.dataset.handler import DataHandlerLP

    info = manifest.get("fitted_dataset") or {}
    path = model_dir / str(info.get("file") or FITTED_DATASET)
    if not path.exists():
        raise FittedStateError(f"missing {path.name}")
    blob = path.read_bytes()
    if _sha256_bytes(blob) != info.get("sha256"):
        raise FittedStateError(f"{path.name}: sha256 mismatch")
    dataset = pickle.loads(blob)
    schema = feature_schema(dataset.handler)
    if schema["sha256"] != (manifest.get("feature_schema") or {}).get("sha256"):
        raise FittedStateError("restored feature schema differs from manifest")
    if fitted_fingerprint(dataset) != manifest.get("fitted_fingerprint"):
        raise FittedStateError("restored fitted state differs from manifest")
    dataset.config(handler_kwargs={"start_time": start, "end_time": end}, segments={"test": (start, end)})
    dataset.setup_data(handler_kwargs={"init_type": DataHandlerLP.IT_LS})
    return dataset
