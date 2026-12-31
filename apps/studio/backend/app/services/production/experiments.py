"""Isolated model research: sample reweighting and single-factor A/B.

Every run owns one new directory. Production state is only read, and nothing
here stages a candidate or writes the factor registry.
"""

from __future__ import annotations

import copy
import fcntl
import gc
import io
import hashlib
import importlib
import json
import os
import random
import resource
import shutil
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from qlib.data.dataset.weight import Reweighter

PROTOCOL = "studio_experiment_v1"
REGISTRATION = ("hypothesis", "change", "baseline", "screen_window", "validation_window", "min_days", "min_weeks",
                "on_failure", "seed")
MEMBERS = ("lightgbm", "xgboost", "catboost", "double_ensemble", "linear")
SEEDS = {"LGBModel": "seed", "XGBModel": "seed", "CatBoostModel": "random_seed", "DEnsembleModel": "seed"}
WEIGHTED = {"LGBModel", "XGBModel", "CatBoostModel", "LinearModel"}
INPUTS = ("industry_map.json", "promoted_factors.yaml", "applied_lgb_kwargs.json", "accepted_factors.json")


class ExperimentError(ValueError):
    pass


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _dump(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def check_registration(reg: dict[str, Any]) -> dict[str, Any]:
    missing = [k for k in REGISTRATION if reg.get(k) in (None, "", [])]
    if missing:
        raise ExperimentError(f"registration lacks {','.join(missing)}")
    s, v = reg["screen_window"], reg["validation_window"]
    if not (s[0] <= s[1] < v[0] <= v[1]):
        raise ExperimentError("validation window must follow the screen window")
    from app.services.production import validation_usage

    validation_usage.check_mode(reg)
    return reg


def workspace(cfg: dict[str, Any], out: Path, reg: dict[str, Any], *, authorized_by: str) -> dict[str, Any]:
    """A private copy of the inputs; refuses to live inside production storage."""
    from app.services.production.candidates import weekly_params
    from app.services.production.publication import data_version
    from app.services.production.research_store import root

    check_registration(reg)
    if not (authorized_by or "").strip():
        raise ExperimentError("research training needs a named authorization")
    out = Path(out).resolve()
    prod = Path(cfg["paths"]["signal_dir"]).resolve().parent
    lane = (root(cfg) / "experiments").resolve()
    if (out == prod or prod in out.parents) and lane not in out.parents:
        raise ExperimentError(f"{out} is inside production storage")
    ledger = _ledger_root(cfg)
    if ledger == out or out in ledger.parents or ledger == prod or prod in ledger.parents:
        raise ExperimentError(f"validation ledger {ledger} must live outside the workspace and production storage")
    from app.services.production import validation_usage as vu

    ledger_id = None
    if vu.anchor(cfg).exists() or (ledger / "usage").exists():
        with vu.opened(cfg, ledger) as book:
            ledger_id = book.ledger_id
    out.mkdir(parents=True, exist_ok=False)
    for k in ("signal_dir", "report_dir", "state_dir"):
        (out / k).mkdir()
    src = Path(cfg["paths"]["state_dir"])
    for name in INPUTS:
        if (src / name).is_file():
            shutil.copy2(src / name, out / "state_dir" / name)
    conf = _private(cfg, out, ledger)
    _dump(out / "registration.json", {**reg, "protocol": PROTOCOL, "authorized_by": authorized_by,
                                      "experiment_id": uuid.uuid4().hex, "workspace": str(out),
                                      "registered_at": _now(), "data_version": data_version(conf),
                                      "trading": weekly_params(conf), "label": conf.get("label"),
                                      "segments": conf.get("segments"), "usage_ledger": ledger_id})
    stored = _read_json(out / "registration.json")
    (ledger / "registered").mkdir(parents=True, exist_ok=True)
    _durable(ledger / "registered" / f"{stored['experiment_id']}.json",
             {"sha256": _canon(stored), "screen_window": stored["screen_window"],
              "horizon": vu._horizon(conf) if (conf.get("label") or {}).get("expression") else None})
    return conf


def _ledger_root(cfg: dict[str, Any]) -> Path:
    """Shared record of validation use, kept beside production storage and apart from any workspace."""
    from app.services.production import validation_usage as vu

    given = cfg["paths"].get("validation_ledger")
    return Path(given).resolve() if given else vu.default_root(cfg)


def _usage_anchor(cfg: dict[str, Any]) -> Path:
    from app.services.production import validation_usage as vu

    return vu.anchor(cfg)


def init_usage(cfg: dict[str, Any], *, project: str, by: str, history: list[dict[str, Any]] | None,
               legacy_workspaces: list[Path] = ()) -> dict[str, Any]:
    """Create the project's usage ledger once, declaring every period already viewed."""
    from app.services.production import validation_usage as vu

    return vu.init(cfg, _ledger_root(cfg), project=project, by=by, history=history,
                   legacy_workspaces=legacy_workspaces)


def _book(cfg: dict[str, Any], stored: dict[str, Any] | None = None):
    from app.services.production import validation_usage as vu

    if stored is not None and not stored.get("usage_ledger"):
        raise ExperimentError("usage ledger unavailable: experiment was registered before it was initialized")
    return vu.opened(cfg, _ledger_root(cfg), (stored or {}).get("usage_ledger"))


def register_joint(cfg: dict[str, Any], design: dict[str, Any], window: list[str], *, by: str) -> dict[str, Any]:
    from app.services.production import validation_usage as vu

    with _book(cfg) as book:
        return vu.register_joint(book, cfg, design, window, by)


def register_isolation(cfg: dict[str, Any], dimension: str, a: dict[str, Any], b: dict[str, Any], *,
                       basis: str, by: str) -> dict[str, Any]:
    from app.services.production import validation_usage as vu

    with _book(cfg) as book:
        return vu.register_isolation(book, dimension, a, b, basis, by)


def usage_report(cfg: dict[str, Any]) -> dict[str, Any]:
    with _book(cfg) as book:
        return {"project": book.project, "ledger_id": book.ledger_id, "uses": book.uses(),
                "joint": book.of("joint"), "isolation": book.of("isolation")}


def independent_evidence(cfg: dict[str, Any], attempt_id: str) -> dict[str, Any]:
    """The only way a validation result may count toward promotion."""
    from app.services.production import validation_usage as vu

    with _book(cfg) as book:
        return vu.evidence(book, attempt_id)


def _private(cfg: dict[str, Any], out: Path, ledger: Path) -> dict[str, Any]:
    conf = copy.deepcopy(cfg)
    for k in ("signal_dir", "report_dir", "state_dir"):
        conf["paths"][k] = str(out / k)
    conf["paths"].update(research_root=str(out / "research"), mlflow_uri=f"file:{out / 'mlruns'}",
                         provider_uri=str(Path(cfg["paths"]["provider_uri"]).resolve()),
                         validation_ledger=str(ledger), validation_anchor=str(_usage_anchor(cfg)))
    conf["research_run"] = {"run_id": out.name}
    return conf


def attempt(conf: dict[str, Any], name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run one arm and log it whatever happens."""
    out = Path(conf["paths"]["state_dir"]).parent
    log = out / "attempts.jsonl"
    n = len(log.read_text().splitlines()) + 1 if log.is_file() else 1
    _note_screen(conf, out)
    t0 = time.time()
    try:
        res = {"status": "ok", **fn()}
    except Exception as e:
        res = {"status": "failed", "error": f"{type(e).__name__}:{e}"}
    pred = out / f"pred_{name}.pkl"
    if res["status"] == "ok" and "screen" in res and pred.is_file():
        res["pred_sha256"] = _file_sha(pred)
        res["baseline_sha256"] = _file_sha(out / "pred_baseline.pkl")
    res.update(arm=name, attempt=n, seconds=round(time.time() - t0, 2),
               peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({k: res.get(k) for k in ("attempt", "arm", "status", "error", "seconds", "peak_rss_kb")},
                           ensure_ascii=False) + "\n")
    _dump(out / f"arm_{name}.json", res)
    return res


def _note_screen(conf: dict[str, Any], out: Path) -> None:
    """The screen window counts as viewed before any arm runs."""
    from app.services.production import validation_usage as vu

    stored = _read_json(out / "registration.json")
    if stored.get("usage_ledger") or _usage_anchor(conf).exists():
        with _book(conf) as book:
            if stored.get("usage_ledger") and stored["usage_ledger"] != book.ledger_id:
                raise ExperimentError("usage ledger unavailable: experiment was registered against another ledger")
            vu.note_screen(book, conf, stored)


# -- sample weights ---------------------------------------------------------

def check_weights(w: pd.Series) -> pd.Series:
    if w.index.has_duplicates:
        raise ExperimentError("duplicate weight keys")
    v = w.to_numpy(dtype="float64")
    if not np.isfinite(v).all():
        raise ExperimentError("non-finite weight")
    if (v < 0).any():
        raise ExperimentError("negative weight")
    if not v.sum() > 0:
        raise ExperimentError("weights sum to zero")
    return w.astype("float64")


def weight_stats(w: pd.Series) -> dict[str, Any]:
    v = w.to_numpy(dtype="float64")
    return {"n": int(len(v)), "mean": float(v.mean()), "max": float(v.max()),
            "quantiles": {str(q): float(np.quantile(v, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
            "effective_n": float(v.sum() ** 2 / (v ** 2).sum())}


def decay_weights(index: pd.MultiIndex, half_life: float) -> pd.Series:
    if not half_life > 0:
        raise ExperimentError("half_life must be positive")
    days = index.get_level_values("datetime")
    order = pd.DatetimeIndex(days.unique()).sort_values()
    age = len(order) - 1 - order.get_indexer(days)
    return pd.Series(0.5 ** (age / float(half_life)), index=index)


class SampleWeights(Reweighter):
    """Key-aligned training weights with mean one; validation rows keep unit weight."""

    def __init__(self, weights: pd.Series, valid: pd.Index):
        w = check_weights(weights)
        if len(w.index.intersection(valid)):
            raise ExperimentError("train and valid samples overlap")
        self.train = w / w.mean()
        self.valid = pd.Index(valid)
        self.calls: list[dict[str, Any]] = []

    def reweight(self, data: pd.DataFrame) -> pd.Series:
        idx = data.index
        if idx.has_duplicates:
            raise ExperimentError("duplicate sample keys")
        if len(idx) and idx.isin(self.valid).all():
            out, seg = pd.Series(1.0, index=idx), "valid"
        else:
            out, seg = self.train.reindex(idx), "train"
            if out.isna().any():
                raise ExperimentError(f"{int(out.isna().sum())} samples have no weight")
            out = out / out.mean()
        self.calls.append({"segment": seg, "n": int(len(out)), "mean": float(out.mean()), "max": float(out.max())})
        return out


def supports_weights(spec: dict[str, Any]) -> str | None:
    cls = spec["class"]
    if cls not in WEIGHTED:
        return f"{cls}_has_no_reweighter"
    kw = spec.get("kwargs") or {}
    if cls == "LinearModel" and kw.get("estimator") == "nnls":
        return "nnls_has_no_weights"
    if cls == "LinearModel" and kw.get("include_valid"):
        return "linear_trains_on_valid"
    return None


# -- training -----------------------------------------------------------------

def member_specs(conf: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    from app.services.production.hyperparam import load_applied_lgb_kwargs

    applied = load_applied_lgb_kwargs(conf)
    out = []
    for spec in conf["ensemble"]["models"]:
        if not spec.get("enabled", True):
            continue
        kw = dict(spec.get("kwargs") or {})
        if spec["name"] == "lightgbm" and applied:
            kw.update(applied)
            kw.setdefault("loss", "mse")
        if spec["class"] in SEEDS:
            kw[SEEDS[spec["class"]]] = int(seed)
        out.append({**spec, "kwargs": kw})
    return out


def manifest_check(models: Path, specs: list[dict[str, Any]]) -> dict[str, Any]:
    have = sorted(p.stem for p in Path(models).glob("*.pkl"))
    want = sorted(s["name"] for s in specs)
    return {"configured": want, "stored": have, "expected": sorted(MEMBERS),
            "matches": have == want, "as_planned": want == sorted(MEMBERS)}


def release_memory(dataset=None) -> None:
    """Drop the raw handler copy, which no member reads, and return freed heap to the OS."""
    import ctypes

    h = getattr(dataset, "handler", None)
    if h is not None and hasattr(h, "_data") and hasattr(h, "_learn"):
        del h._data
        h.drop_raw = True
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def fit_members(specs: list[dict[str, Any]], dataset, seed: int,
                weights: Callable[[], SampleWeights] | None = None) -> tuple[dict[str, pd.DataFrame], dict]:
    from qlib.workflow import R

    with R.start(experiment_name="studio_experiment"):
        return _fit_members(specs, dataset, seed, weights)


def _fit_members(specs, dataset, seed, weights):
    from app.services.production.datasets import predict_to_frame

    preds, used = {}, {}
    for spec in specs:
        random.seed(seed)
        np.random.seed(seed)
        model = getattr(importlib.import_module(spec["module_path"]), spec["class"])(**spec["kwargs"])
        if weights is None:
            model.fit(dataset)
        else:
            why = supports_weights(spec)
            if why:
                raise ExperimentError(f"{spec['name']}:{why}")
            rw = weights()
            model.fit(dataset, reweighter=rw)
            segs = [c["segment"] for c in rw.calls]
            if "train" not in segs:
                raise ExperimentError(f"{spec['name']}:weights_not_consumed")
            used[spec["name"]] = rw.calls
        preds[spec["name"]] = predict_to_frame(model, dataset, segment="test")
        del model
        release_memory()
    return preds, used


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _baseline_identity(conf: dict[str, Any], task: dict[str, Any], specs: list[dict[str, Any]], seed: int,
                       weights: dict[str, float]) -> str:
    from app.services.production.train_ensemble import _ensemble_blend_params

    norm, ema, *_ = _ensemble_blend_params(conf)
    body = {"task": task.get("cache_key"), "specs": specs, "seed": seed, "weights": weights, "norm": norm,
            "ema": ema, "market": conf.get("market")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def freeze_baseline(conf: dict[str, Any], preds: dict[str, pd.DataFrame], task: dict[str, Any],
                    specs: list[dict[str, Any]], seed: int, weights: dict[str, float]) -> None:
    """Keep the trained control so later experiments compare against the same one."""
    out = Path(conf["paths"]["state_dir"]).parent
    pd.to_pickle(preds, out / "members_baseline.pkl")
    _dump(out / "baseline.json", {"identity": _baseline_identity(conf, task, specs, seed, weights), "task": task,
                                  "seed": seed, "specs": specs, "ensemble_weights": weights,
                                  "pred_sha256": _file_sha(out / "pred_baseline.pkl"),
                                  "members_sha256": _file_sha(out / "members_baseline.pkl")})


def load_baseline(src: Path, identity: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    src = Path(src)
    meta = json.loads((src / "baseline.json").read_text(encoding="utf-8"))
    if meta.get("identity") != identity:
        raise ExperimentError("frozen baseline was trained on different inputs")
    if _file_sha(src / "pred_baseline.pkl") != meta.get("pred_sha256"):
        raise ExperimentError("frozen baseline predictions were altered")
    return pd.read_pickle(src / "pred_baseline.pkl"), meta


def blend(conf: dict[str, Any], preds: dict[str, pd.DataFrame], weights: dict[str, float], end: str) -> pd.DataFrame:
    from app.services.production.online import blend_scope
    from app.services.production.train_ensemble import _ensemble_blend_params, combine_ensemble

    norm, ema, *_ = _ensemble_blend_params(conf)
    return combine_ensemble(preds, weights=weights, norm=norm, ema_span=ema, scope=blend_scope(conf, end))


# -- comparison ---------------------------------------------------------------

def _finite_scores(frame: pd.DataFrame) -> pd.Series:
    s = frame["score"].astype("float64").replace([np.inf, -np.inf], np.nan).dropna()
    return s


def _lock_topk(score: pd.Series, day, topk: int) -> tuple[list[str], bool]:
    try:
        row = score.xs(day, level="datetime")
    except KeyError:
        return [], False
    ordered = sorted(row.items(), key=lambda kv: (-float(kv[1]), str(kv[0])))
    names = [str(k) for k, _ in ordered[:topk]]
    return names, len(ordered) >= topk


def rank_shift(base: pd.DataFrame, other: pd.DataFrame, topk: int = 10) -> dict[str, Any]:
    """Lock each side's own finite TopK, then compare. Ties break by instrument code."""
    a, b = _finite_scores(base), _finite_scores(other)
    days = sorted(set(a.index.get_level_values("datetime")) | set(b.index.get_level_values("datetime")))
    both = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    swaps, overlap, incomplete = [], [], []
    rank_move = []
    for d in days:
        left, left_ok = _lock_topk(a, d, topk)
        right, right_ok = _lock_topk(b, d, topk)
        sa, sb = set(left), set(right)
        overlap.append(len(sa & sb) / topk)
        swaps.append({"session": str(pd.Timestamp(d).date()), "in": sorted(sb - sa), "out": sorted(sa - sb),
                      "base_n": len(left), "other_n": len(right),
                      "complete": left_ok and right_ok})
        if not (left_ok and right_ok):
            incomplete.append(str(pd.Timestamp(d).date()))
        common = both.xs(d, level="datetime") if d in set(both.index.get_level_values("datetime")) else None
        if common is not None and len(common):
            ra = common["a"].rank(ascending=False, method="first")
            rb = common["b"].rank(ascending=False, method="first")
            rank_move.append(float((ra - rb).abs().mean()))
    return {"sessions": len(swaps), "common_rows": int(len(both)), "base_rows": int(len(base)),
            "other_rows": int(len(other)), "topk_overlap": float(np.mean(overlap)) if overlap else None,
            "mean_rank_move": float(np.mean(rank_move)) if rank_move else None,
            "incomplete_sessions": incomplete, "swaps": swaps}


def member_relations(preds: dict[str, pd.DataFrame], weights: dict[str, float]) -> dict[str, Any]:
    mat = pd.concat({k: v["score"] for k, v in preds.items()}, axis=1).dropna()
    ranked = mat.groupby(level="datetime").rank(pct=True)
    w = np.array(list(weights.values()), dtype=float)
    w = w / w.sum()
    return {"rank_corr": ranked.corr().round(4).to_dict(), "weight_hhi": float((w ** 2).sum()),
            "rows": int(len(mat))}


def compare(conf: dict[str, Any], base: pd.DataFrame, other: pd.DataFrame, window: list[str],
            reg: dict[str, Any]) -> dict[str, Any]:
    from app.services.production.candidates import weekly_comparison
    from app.services.production.evaluation_contract import _slice, compare_on_common_sample
    from app.services.production.universe import ExecutionScope

    scope = ExecutionScope.from_cfg(conf)
    ev = compare_on_common_sample(conf, base, other, lookback_days=10_000, window=tuple(window), diagnostics=True)
    wk = weekly_comparison(conf, base, other, window[0], window[1],
                           detail_dir=Path(conf["paths"]["state_dir"]).parent / "weekly_details")
    a, b = (scope.restrict(_slice(x, *window)) for x in (base, other))
    days = (ev.get("sessions") or {}).get("ic_valid") or 0
    weeks = (wk.get("frozen_exposure") or {}).get("n_weeks") or 0
    return {"window": list(window), "ranking": ev, "weekly": wk, "shift": rank_shift(a, b),
            "sufficient": days >= int(reg["min_days"]) and weeks >= int(reg["min_weeks"]),
            "denominators": {"ic_days": days, "weeks": weeks}}


def _train_index(dataset, seg: str) -> pd.Index:
    from qlib.data.dataset.handler import DataHandlerLP

    return dataset.prepare(seg, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L).index


def run_reweight(conf: dict[str, Any], reg: dict[str, Any], *, weights: dict[str, float], half_life: float,
                 members: list[str], models: Path | None = None, built: dict[str, Any] | None = None,
                 tolerance: float = 1e-4, baseline_from: Path | None = None) -> dict[str, Any]:
    """Baseline, all-ones and time-decay arms; only ``members`` are reweighted."""
    from app.services.production.datasets import build_handler_dataset

    out = Path(conf["paths"]["state_dir"]).parent
    seed = int(reg["seed"])
    specs = member_specs(conf, seed)
    by = {s["name"]: s for s in specs}
    bad = {m: supports_weights(by[m]) if m in by else "not_configured" for m in members}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        raise ExperimentError(f"members cannot be reweighted: {bad}")
    if set(weights) != set(by):
        raise ExperimentError("frozen ensemble weights must name every configured member")
    built = built or build_handler_dataset(conf, reg["validation_window"][1])
    ds = built["dataset"]
    release_memory(ds)
    tr, va = _train_index(ds, "train"), _train_index(ds, "valid")
    release_memory()
    report: dict[str, Any] = {"protocol": PROTOCOL, "members": manifest_check(models, specs) if models else None,
                              "task": built.get("task_manifest"), "reweighted": members, "ensemble_weights": weights,
                              "half_life": half_life, "arms": {}}
    bp: dict[str, pd.DataFrame] = {}

    def baseline():
        if baseline_from is not None:
            src = Path(baseline_from)
            _, meta = load_baseline(src, _baseline_identity(conf, built.get("task_manifest") or {}, specs, seed,
                                                            weights))
            if _file_sha(src / "members_baseline.pkl") != meta.get("members_sha256"):
                raise ExperimentError("frozen baseline members were altered")
            bp.update(pd.read_pickle(src / "members_baseline.pkl"))
            return {"members": sorted(bp), "reused_from": str(src)}
        bp.update(fit_members(specs, ds, seed)[0])
        return {"members": sorted(bp)}

    base = attempt(conf, "baseline", baseline)
    if base["status"] != "ok":
        report["status"] = "baseline_failed"
        _dump(out / "report.json", report)
        return report
    bsig = blend(conf, bp, weights, built["end"])
    bsig.to_pickle(out / "pred_baseline.pkl")
    freeze_baseline(conf, bp, built.get("task_manifest") or {}, specs, seed, weights)
    report["relations"] = member_relations(bp, weights)
    report["arms"]["baseline"] = base
    arms = {"ones": pd.Series(1.0, index=tr), "decay": decay_weights(tr, half_life)}
    for name, w in arms.items():
        def arm(w=w, name=name):
            p, used = fit_members([by[m] for m in members], ds, seed, lambda: SampleWeights(w, va))
            sig = blend(conf, {**bp, **p}, weights, built["end"])
            sig.to_pickle(out / f"pred_{name}.pkl")
            diff = {m: float((p[m]["score"] - bp[m]["score"]).abs().max()) for m in members}
            res = {"weights": weight_stats(w / w.mean()), "consumed": used, "max_member_diff": diff}
            if name == "ones":
                res["matches_baseline"] = all(v <= tolerance for v in diff.values())
                res["tolerance"] = tolerance
            else:
                res["screen"] = compare(conf, bsig, sig, reg["screen_window"], reg)
            return res

        report["arms"][name] = attempt(conf, name, arm)
    ones = report["arms"]["ones"]
    report["status"] = "ok" if ones.get("matches_baseline") and report["arms"]["decay"]["status"] == "ok" \
        else "inconclusive"
    report["validation"] = "not_opened"
    _dump(out / "report.json", report)
    return report


# -- one-shot validation ------------------------------------------------------

VALIDATION_PROTOCOL = "validation_once_v1"
_STAMPED = ("protocol", "authorized_by", "registered_at", "data_version", "trading", "label", "segments",
            "experiment_id", "workspace", "usage_ledger")


def _canon(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ExperimentError(f"{path.name} unreadable: {e}") from None
    if not isinstance(body, dict):
        raise ExperimentError(f"{path.name} unreadable")
    return body


def _durable(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, default=str))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _ledger(conf: dict[str, Any], stored: dict[str, Any]) -> Path:
    root_ = conf["paths"].get("validation_ledger")
    if not root_ or not stored.get("experiment_id"):
        raise ExperimentError("registration predates the validation ledger; register a new experiment")
    eid = str(stored["experiment_id"])
    seal = Path(root_) / "registered" / f"{eid}.json"
    if Path(eid).name != eid or not seal.is_file() or _read_json(seal).get("sha256") != _canon(stored):
        raise ExperimentError("registration changed or is unknown to the validation ledger")
    return Path(root_) / _canon({k: stored.get(k) for k in REGISTRATION})[:32]


@contextmanager
def _exclusive(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    with (d / ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _events(d: Path) -> list[dict[str, Any]]:
    f = d / "events.jsonl"
    if not f.is_file():
        return []
    try:
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    except ValueError:
        raise ExperimentError("validation ledger is damaged; window treated as already used") from None


def _event(d: Path, state: str, **kw) -> dict[str, Any]:
    row = {"state": state, "at": _now(), "pid": os.getpid(), **kw}
    with (d / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return row


def _settle(d: Path) -> list[dict[str, Any]]:
    """Under the lock, a start without an end belongs to a process that died."""
    ev = _events(d)
    if ev and ev[-1]["state"] == "started":
        aid = ev[-1]["attempt_id"]
        res = d / "result.json"
        if res.is_file() and _read_json(res).get("attempt_id") == aid:
            ev.append(_event(d, "done", attempt_id=aid, result_sha256=_file_sha(res), note="settled_after_exit"))
        else:
            ev.append(_event(d, "interrupted", attempt_id=aid, stage="unknown",
                             recovery="explicit same-input recovery only, within max_recoveries"))
    return ev


def _identity(conf: dict[str, Any], out: Path, stored: dict[str, Any], arm: str) -> dict[str, Any]:
    from app.services.production.candidates import weekly_params
    from app.services.production.publication import data_version
    from app.services.production.universe import ExecutionScope

    if not arm or Path(arm).name != arm or arm == "baseline":
        raise ExperimentError(f"arm {arm!r} has no screen result")
    files = {"candidate_sha256": out / f"pred_{arm}.pkl", "baseline_sha256": out / "pred_baseline.pkl",
             "arm_sha256": out / f"arm_{arm}.json", "report_sha256": out / "report.json"}
    gone = [p.name for p in files.values() if not p.is_file()]
    if gone:
        raise ExperimentError(f"screen inputs missing: {','.join(gone)}")
    state = Path(conf["paths"]["state_dir"])
    body = {k: v for k, v in conf.items() if k not in ("paths", "research_run")}
    scope = ExecutionScope.from_cfg(conf)
    return {"experiment_id": stored["experiment_id"], "arm": arm, "registration_sha256": _canon(stored),
            **{k: _file_sha(p) for k, p in files.items()},
            "config_digest": _canon([body, {n: _file_sha(state / n) for n in INPUTS if (state / n).is_file()},
                                     scope.scope_id, scope.membership_digest]),
            "data_version": data_version(conf), "trading": weekly_params(conf), "label": conf.get("label"),
            "screen_window": list(stored["screen_window"]), "validation_window": list(stored["validation_window"])}


def _same_registration(reg: dict[str, Any], stored: dict[str, Any]) -> None:
    diff = [k for k in {*REGISTRATION, "max_recoveries", "validation_mode", "joint_design", *(k for k in reg if k not in _STAMPED)}
            if reg.get(k) != stored.get(k)]
    if diff:
        raise ExperimentError(f"registration changed: {','.join(sorted(diff))}")


def _legacy_used(out: Path) -> bool:
    return (out / "validation.json").exists() or (out / "validation.started.json").exists()


def select_arm(conf: dict[str, Any], reg: dict[str, Any], arm: str, *, basis: str, by: str) -> dict[str, Any]:
    """Bind the single arm that may see the validation window, before any of it is read."""
    from app.services.production.evaluation_contract import label_horizon
    from app.services.production.time_contract import provider_calendar

    if not (basis or "").strip() or not (by or "").strip():
        raise ExperimentError("selection needs a basis and a named selector")
    out = Path(conf["paths"]["state_dir"]).parent.resolve()
    if _legacy_used(out):
        raise ExperimentError("validation window already used")
    stored = _read_json(out / "registration.json")
    _same_registration(reg, stored)
    d = _ledger(conf, stored)
    with _exclusive(d):
        if _events(d) or (d / "selection.json").exists():
            raise ExperimentError("an arm is already registered for this experiment")
        if stored.get("workspace") != str(out):
            raise ExperimentError("workspace was moved or copied")
        check_registration(stored)
        s, v = stored["screen_window"], stored["validation_window"]
        cal = provider_calendar(conf["paths"]["provider_uri"])
        gap = sum(s[1] < x < v[0] for x in cal)
        if gap < label_horizon(conf):
            raise ExperimentError(f"purge gap {gap} < label horizon {label_horizon(conf)}")
        ident = _identity(conf, out, stored, arm)
        if ident["data_version"] != stored.get("data_version") or ident["trading"] != stored.get("trading") \
                or ident["label"] != stored.get("label"):
            raise ExperimentError("data, trading parameters or label changed since registration")
        rep, res = _read_json(out / "report.json"), _read_json(out / f"arm_{arm}.json")
        scr = res.get("screen") or {}
        prof = (res.get("profile") or {}).get("score")
        if rep.get("status") != "ok" or res.get("status") != "ok" or scr.get("sufficient") is not True \
                or (scr.get("ranking") or {}).get("status") != "ok" or list(scr.get("window") or []) != list(s) \
                or (prof is not None and prof.get("passed") is not True):
            raise ExperimentError(f"arm {arm} did not pass the screen")
        if (res.get("pred_sha256"), res.get("baseline_sha256")) != (ident["candidate_sha256"],
                                                                    ident["baseline_sha256"]):
            raise ExperimentError("predictions changed since the screen")
        limit = stored.get("max_recoveries", 0)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= 3:
            raise ExperimentError("max_recoveries must be an integer in [0, 3]")
        sel = {**ident, "protocol": VALIDATION_PROTOCOL, "basis": basis.strip(), "selected_by": by.strip(),
               "selected_at": _now(), "workspace": str(out), "purge_sessions": gap, "max_recoveries": limit,
               "screen": scr.get("denominators")}
        sel["digest"] = _canon(sel)
        if stored.get("validation_mode") == "joint":
            from app.services.production import validation_usage as vu

            with _book(conf, stored) as book:
                vu.bind(book, conf, stored, arm)
        _durable(d / "selection.json", sel)
        _event(d, "registered", arm=arm, selection=sel["digest"])
        _dump(out / "selection.json", sel)
        return sel


def validation_state(conf: dict[str, Any]) -> dict[str, Any]:
    out = Path(conf["paths"]["state_dir"]).parent.resolve()
    stored = _read_json(out / "registration.json")
    d = _ledger(conf, stored)
    if not d.is_dir():
        return {"state": "not_registered", "attempt_id": None, "events": []}
    with _exclusive(d):
        ev = _settle(d)
        if stored.get("usage_ledger") and ev:
            with _book(conf, stored) as book:
                ev = _reconcile(book, d, ev)
    return {"state": ev[-1]["state"] if ev else "not_registered",
            "attempt_id": ev[-1].get("attempt_id") if ev else None, "events": ev, "ledger": str(d)}


def _result(d: Path) -> dict[str, Any]:
    r = _read_json(d / "result.json")
    wk, rk = r.get("weekly") or {}, r.get("ranking") or {}
    return {"sha256": _file_sha(d / "result.json"), "sufficient": r.get("sufficient") is True,
            "denominators": r.get("denominators"), "ranking_status": rk.get("status"),
            "ic": {s: (rk.get(s) or {}).get("ic_main_board") for s in ("champion", "challenger")},
            "weekly_mode": wk.get("evidence_mode"), "net_gain": (wk.get("frozen_exposure") or {}).get("net_gain")}


def _reconcile(book, d: Path, ev: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bring the per-registration and project records together after a crash."""
    use = book.find(local=d.name)
    if use is None or use["kind"] == "legacy":
        return ev
    last = ev[-1]
    if last.get("attempt_id") != use["attempt_id"]:
        ev.append(_event(d, "started", attempt_id=use["attempt_id"], arm=use["arm"],
                         selection=use["selection"], note="claimed_in_usage_ledger"))
        ev = _settle(d)
        last = ev[-1]
    if use["state"] in ("started", "recovered") and last["state"] in ("done", "failed", "interrupted"):
        kw = {"result": _result(d)} if last["state"] == "done" else {"note": "settled_after_exit"}
        book.add("event", use_id=use["use_id"], state=last["state"], attempt_id=use["attempt_id"],
                 operator=use["events"][-1].get("operator"), **kw)
    return ev


def open_validation(conf: dict[str, Any], reg: dict[str, Any], arm: str, *,
                    recover: dict[str, str] | None = None) -> dict[str, Any]:
    """Score the registered arm on the validation window, once.

    The start is durable before any validation input is read. After a failure the window stays
    used; ``recover`` may rerun the identical inputs only within the pre-registered allowance.
    """
    out = Path(conf["paths"]["state_dir"]).parent.resolve()
    if _legacy_used(out):
        raise ExperimentError("validation window already used")
    stored = _read_json(out / "registration.json")
    d = _ledger(conf, stored)
    if not d.is_dir():
        raise ExperimentError("no arm registered for validation")
    with _exclusive(d):
        ev = _settle(d)
        if not ev:
            raise ExperimentError("no arm registered for validation")
        from app.services.production import validation_usage as vu

        if stored.get("usage_ledger"):
            with _book(conf, stored) as book:
                ev = _reconcile(book, d, ev)
        last = ev[-1]
        prior = None
        if last["state"] != "registered":
            if last["state"] == "done" or recover is None:
                raise ExperimentError(f"validation window already used ({last['state']}, {last.get('attempt_id')})")
            prior = ev[1]["attempt_id"]
        elif recover is not None:
            raise ExperimentError("nothing to recover")
        sel = _read_json(d / "selection.json")
        if sel.get("digest") != _canon({k: v for k, v in sel.items() if k != "digest"}) \
                or sel["digest"] != ev[0].get("selection"):
            raise ExperimentError("selection record altered")
        if arm != sel["arm"]:
            raise ExperimentError(f"registered arm is {sel['arm']}, not {arm}")
        if sel["workspace"] != str(out) or sel["experiment_id"] != stored.get("experiment_id"):
            raise ExperimentError("workspace was moved or copied")
        _same_registration(reg, stored)
        ident = _identity(conf, out, stored, arm)
        diff = [k for k, v in ident.items() if sel.get(k) != v]
        if diff:
            raise ExperimentError(f"validation inputs changed: {','.join(diff)}")
        extra: dict[str, Any] = {}
        if prior:
            by, why = (recover.get("by") or "").strip(), (recover.get("reason") or "").strip()
            if not by or not why:
                raise ExperimentError("recovery needs a named operator and a reason")
            if sum(e["state"] == "started" for e in ev) > sel["max_recoveries"]:
                raise ExperimentError("validation window already used; no recovery allowance left")
            extra = {"recovered_from": prior, "recovered_by": by, "recovery_reason": why}
        aid = uuid.uuid4().hex
        with _book(conf, stored) as book:
            if prior:
                use = book.find(local=d.name)
                if use is None or use["use_id"] != prior:
                    raise ExperimentError("usage ledger unavailable: no matching claim to recover")
                proof = vu.recover(book, use, sel, aid, extra["recovered_by"], extra["recovery_reason"])
            else:
                arms = sorted(k for k, v in (_read_json(out / "report.json").get("arms") or {}).items()
                              if isinstance(v, dict) and "screen" in v)
                proof = vu.claim(book, conf, stored, sel, aid=aid, local=d.name, candidates=arms)
        who = extra.get("recovered_by") or sel["selected_by"]

        def close(state: str, **kw) -> None:
            with _book(conf, stored) as book:
                book.add("event", use_id=proof["use_id"], state=state, attempt_id=aid, operator=who, **kw)

        start = _event(d, "started", attempt_id=aid, arm=arm, selection=sel["digest"], **extra)
        stage = "load"
        try:
            frames = []
            for name, key in (("baseline", "baseline_sha256"), (arm, "candidate_sha256")):
                raw = (out / f"pred_{name}.pkl").read_bytes()
                if hashlib.sha256(raw).hexdigest() != sel[key]:
                    raise ExperimentError(f"validation inputs changed: {key}")
                frames.append(pd.read_pickle(io.BytesIO(raw)))
            stage = "compare"
            res = compare(conf, frames[0], frames[1], list(sel["validation_window"]), stored)
            stage = "write_result"
            body = {**res, "arm": arm, "opened_at": start["at"], "attempt_id": aid,
                    "selection": sel["digest"], **extra,
                    "evidence": {**proof, "promotion_eligible": proof["independent"]
                                 and res.get("sufficient") is True}}
            _dump(out / "validation.json", body)
            _durable(d / "result.json", body)
        except BaseException as e:
            (out / "validation.json").unlink(missing_ok=True)
            _event(d, "failed" if isinstance(e, Exception) else "interrupted", attempt_id=aid, stage=stage,
                   error=f"{type(e).__name__}:{e}")
            close("failed" if isinstance(e, Exception) else "interrupted", stage=stage,
                  error=f"{type(e).__name__}:{e}"[:300])
            raise
        _event(d, "done", attempt_id=aid, result_sha256=_file_sha(d / "result.json"))
        close("done", result=_result(d))
        return body


# -- factors ------------------------------------------------------------------

def industry_relative(close: pd.Series, history: pd.DataFrame | None, scope: Any) -> pd.Series:
    """``ind_rel_rev_5d`` from point-in-time industry membership inside each day's eligible set."""
    need = {"instrument", "l2", "available_from"}
    if history is None or history.empty or not need <= set(history.columns):
        raise ExperimentError("blocked:no_point_in_time_industry")
    wide = close.unstack("instrument").sort_index()
    ret = (wide / wide.shift(5) - 1).stack(future_stack=True).rename("ret").reset_index()
    ret.columns = ["datetime", "instrument", "ret"]
    h = history.assign(available_from=pd.to_datetime(history["available_from"])).sort_values("available_from")
    m = pd.merge_asof(ret.sort_values("datetime"), h[["instrument", "l2", "available_from"]], left_on="datetime",
                      right_on="available_from", by="instrument")
    keep = [i in scope.members(str(d.date())) for d, i in zip(m["datetime"], m["instrument"])]
    m = m[keep].dropna(subset=["l2", "ret"])
    rel = m["ret"] - m.groupby(["datetime", "l2"])["ret"].transform("median")
    return pd.Series(-rel.to_numpy(), index=pd.MultiIndex.from_frame(m[["datetime", "instrument"]])).sort_index()


def factor_profile(frame: pd.DataFrame, sessions: list[str], scope: Any, gates: dict[str, Any],
                   others: list[str], *, layers: int = 5) -> dict[str, Any]:
    from app.services.production.factor_gate import exposure, score_factor

    if "factor" not in frame.columns or "label" not in frame.columns:
        raise ExperimentError("blocked:missing_column")
    score = score_factor(frame, sessions, scope, gates)
    f = scope.restrict(frame).replace([np.inf, -np.inf], np.nan)
    g = f.groupby(level="datetime")
    pct = g["factor"].rank(pct=True)
    bucket = np.minimum((pct * layers).apply(np.ceil), layers)
    lay = f["label"].groupby(bucket).mean()
    mono = float(pd.Series(lay.to_numpy()).corr(pd.Series(np.arange(len(lay), dtype=float)), method="spearman")) \
        if len(lay) > 2 else None
    wide = pct.unstack("instrument")
    top = wide >= 1 - 1 / layers
    turn = (top & ~top.shift(1, fill_value=False)).sum(axis=1) / top.sum(axis=1).replace(0, np.nan)
    ics = pd.Series({r["session"]: r["ic"] for r in score.get("daily") or [] if r.get("ic") is not None},
                    dtype=float)
    yearly = ics.groupby(ics.index.str[:4]).mean().round(6).to_dict() if len(ics) else {}
    exp = exposure(f, others)
    collinear = [k for k, v in exp["rank_corr"].items() if v is not None and abs(v) >= 0.9]
    return {"score": score, "layers": {int(k): float(v) for k, v in lay.items()}, "monotonicity": mono,
            "top_layer_turnover": float(turn.iloc[1:].mean()) if len(turn) > 1 else None,
            "ic_by_year": yearly, "exposure": exp, "collinear_with": collinear}


def factor_admission(conf: dict[str, Any], name: str, expression: str) -> str | None:
    from app.services.production.factor_contract import FactorRejected, validate_factor
    from app.services.production.factor_promote import load_promoted, quarantine_reason

    if name == "amt_turn_z_20":
        return "quarantined:amt_turn_z_20_pending_reacceptance"
    if name.startswith("ind_"):
        return "blocked:industry_factor_needs_point_in_time_history_and_handler_support"
    try:
        spec = validate_factor(expression)
    except FactorRejected as e:
        return f"rejected:{e}"
    why = quarantine_reason(conf, name, expression)
    if why:
        return why
    reg = load_promoted(conf)
    for f in reg.get("factors") or []:
        if isinstance(f, dict) and f.get("expression") and validate_factor(f["expression"]).factor_id == spec.factor_id:
            return f"already_registered:{f.get('name')}"
    return None


def _task(conf: dict[str, Any], end: str, extras: list[dict[str, str]]) -> tuple[dict[str, Any], str, dict]:
    from app.services.production.datasets import _manifest
    from app.services.production.time_contract import label_future_offsets, provider_calendar, strict_segments

    cal = provider_calendar(conf["paths"]["provider_uri"])
    lab = conf["label"]["expression"]
    s = conf["segments"]
    segs = strict_segments(cal, {"train": s["train"], "valid": s["valid"], "test": (s["test_start"], end)},
                           max_future=label_future_offsets(lab)[1])["effective"]
    market = conf["market"].get("train_instruments") or conf["market"]["instruments"]
    return segs, market, _manifest(conf, cal, segs, lab, "Alpha158Promoted" if extras else "Alpha158", market, extras)


def _dataset_with(conf: dict[str, Any], end: str, extras: list[dict[str, str]]) -> dict[str, Any]:
    from qlib.contrib.data.handler import Alpha158
    from qlib.data.dataset import DatasetH

    from app.services.production.common import ensure_qlib
    from app.services.production.handlers import Alpha158Promoted

    ensure_qlib(conf)
    lab = conf["label"]["expression"]
    segs, market, task = _task(conf, end, extras)
    kw = dict(instruments=market, start_time=segs["train"][0], end_time=end, fit_start_time=segs["train"][0],
              fit_end_time=segs["train"][1], label=([lab], [conf["label"].get("name") or "LABEL0"]))
    h = Alpha158Promoted(extra_features=extras, **kw) if extras else Alpha158(**kw)
    return {"dataset": DatasetH(handler=h, segments={k: tuple(v) for k, v in segs.items()}), "end": end,
            "task_manifest": task}


def run_factor_ab(conf: dict[str, Any], reg: dict[str, Any], factors: list[dict[str, str]], *,
                  weights: dict[str, float], build: Callable[..., dict[str, Any]] = _dataset_with,
                  profile: Callable[[dict[str, str]], dict[str, Any]] | None = None,
                  baseline_from: Path | None = None) -> dict[str, Any]:
    """Add one candidate factor at a time to the frozen baseline feature set."""
    from app.services.production.factor_promote import factor_states, load_extra_features

    out = Path(conf["paths"]["state_dir"]).parent
    seed, end = int(reg["seed"]), reg["validation_window"][1]
    specs = member_specs(conf, seed)
    if set(weights) != {s["name"] for s in specs}:
        raise ExperimentError("frozen ensemble weights must name every configured member")
    extras = load_extra_features(conf)
    report: dict[str, Any] = {"protocol": PROTOCOL, "registry": factor_states(conf), "baseline_extras": extras,
                              "candidates": factors, "arms": {}}

    def train(name: str, feats: list[dict[str, str]]) -> tuple[pd.DataFrame, dict[str, Any]]:
        built = build(conf, end, feats)
        release_memory(built["dataset"])
        preds, _ = fit_members(specs, built["dataset"], seed)
        task = built.get("task_manifest") or {}
        del built
        release_memory()
        sig = blend(conf, preds, weights, end)
        sig.to_pickle(out / f"pred_{name}.pkl")
        return sig, task

    holder: dict[str, pd.DataFrame] = {}

    def baseline():
        if baseline_from is not None:
            from app.services.production.common import ensure_qlib

            task = _task(conf, end, extras)[2]
            holder["b"], _ = load_baseline(baseline_from, _baseline_identity(conf, task, specs, seed, weights))
            shutil.copy2(Path(baseline_from) / "pred_baseline.pkl", out / "pred_baseline.pkl")
            ensure_qlib(conf)
            return {"task": task, "reused_from": str(baseline_from)}
        holder["b"], task = train("baseline", extras)
        return {"task": task}

    report["arms"]["baseline"] = attempt(conf, "baseline", baseline)
    if "b" not in holder:
        report["status"] = "baseline_failed"
        _dump(out / "report.json", report)
        return report
    for fac in factors:
        name = fac["name"]
        why = factor_admission(conf, name, fac.get("expression") or "")
        if why:
            report["arms"][name] = attempt(conf, name, lambda why=why: {"status": "blocked", "error": why})
            continue

        def arm(fac=fac, name=name):
            prof = (profile or (lambda x: profile_from_provider(conf, x, reg["screen_window"], holder["b"],
                                                                extras)))(fac)
            sig, task = train(name, [*extras, {"name": name, "expression": fac["expression"]}])
            return {"task": task, "profile": prof, "screen": compare(conf, holder["b"], sig, reg["screen_window"], reg)}

        report["arms"][name] = attempt(conf, name, arm)
    report["attempts"] = len((out / "attempts.jsonl").read_text().splitlines())
    report["status"] = "ok"
    report["validation"] = "not_opened"
    _dump(out / "report.json", report)
    return report


def profile_from_provider(conf: dict[str, Any], fac: dict[str, str], window: list[str], base: pd.DataFrame,
                          extras: list[dict[str, str]]) -> dict[str, Any]:
    from qlib.data import D

    from app.services.production.factor_gate import EXPOSURE
    from app.services.production.time_contract import provider_calendar
    from app.services.production.universe import ExecutionScope

    scope = ExecutionScope.from_cfg(conf)
    sessions = [d for d in provider_calendar(conf["paths"]["provider_uri"]) if window[0] <= d <= window[1]]
    cols = {"factor": fac["expression"], "label": conf["label"]["expression"], **EXPOSURE,
            **{f"existing:{e['name']}": e["expression"] for e in extras}}
    f = D.features(D.instruments(scope.pool), list(cols.values()), start_time=sessions[0], end_time=sessions[-1])
    f.columns = list(cols)
    f = f.reorder_levels(["datetime", "instrument"]).sort_index()
    f["baseline"] = base["score"].reindex(f.index)
    gates = conf.get("factor_gates") or {}
    return factor_profile(f, sessions, scope, gates, [c for c in f.columns if c not in ("factor", "label")])


def cli(kind: str, argv: list[str] | None = None) -> int:
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description=f"Isolated {kind} experiment")
    ap.add_argument("--config", required=True)
    ap.add_argument("--plan", required=True, help="JSON registration plus ensemble_weights and arm settings")
    ap.add_argument("--out", required=True)
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--select", metavar="ARM", help="register the one arm allowed into validation")
    ap.add_argument("--basis", default="", help="why this arm was selected")
    ap.add_argument("--validate", metavar="ARM", help="open the validation window of an existing run")
    ap.add_argument("--recover", metavar="REASON", help="rerun a failed validation on identical inputs")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    out = Path(a.out).resolve()
    if a.select or a.validate:
        conf = _private(cfg, out, _ledger_root(cfg))
        if a.select:
            sel = select_arm(conf, plan, a.select, basis=a.basis, by=a.authorized_by)
            print(json.dumps({"arm": sel["arm"], "selection": sel["digest"]}))
            return 0
        rec = {"by": a.authorized_by, "reason": a.recover} if a.recover else None
        res = open_validation(conf, plan, a.validate, recover=rec)
        print(json.dumps({**res["denominators"], "attempt_id": res["attempt_id"],
                          "evidence": {k: res["evidence"][k] for k in (
                              "mode", "independent", "already_viewed", "promotion_eligible")}}))
        return 0
    models = Path(cfg["paths"]["signal_dir"]) / "models"
    conf = workspace(cfg, out, plan, authorized_by=a.authorized_by)
    w = {k: float(v) for k, v in plan["ensemble_weights"].items()}
    if kind == "reweight":
        rep = run_reweight(conf, plan, weights=w, half_life=float(plan["half_life"]), members=plan["members"],
                           models=models,
                           baseline_from=Path(plan["baseline_from"]) if plan.get("baseline_from") else None)
    else:
        rep = run_factor_ab(conf, plan, plan["factors"], weights=w,
                            baseline_from=Path(plan["baseline_from"]) if plan.get("baseline_from") else None)
    print(json.dumps({"status": rep["status"], "report": str(out / "report.json")}))
    return 0 if rep["status"] == "ok" else 1


def usage_cli(argv: list[str] | None = None) -> int:
    import argparse

    import yaml

    from app.services.production import validation_usage as vu

    ap = argparse.ArgumentParser(description="Project-wide validation usage ledger")
    ap.add_argument("--config", required=True)
    ap.add_argument("--by", default="")
    sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("init")
    i.add_argument("--project", required=True)
    i.add_argument("--history", required=True, help="JSON list of viewed periods, or 'known'")
    i.add_argument("--legacy", action="append", default=[])
    j = sp.add_parser("joint")
    j.add_argument("--design", required=True, help="JSON with design and window")
    s = sp.add_parser("isolate")
    s.add_argument("--dimension", required=True)
    s.add_argument("--other-config", required=True)
    s.add_argument("--basis", required=True)
    sp.add_parser("report")
    e = sp.add_parser("evidence")
    e.add_argument("attempt_id")
    a = ap.parse_args(argv)
    load = lambda f: yaml.safe_load(Path(f).read_text(encoding="utf-8"))  # noqa: E731
    cfg = load(a.config)
    try:
        if a.cmd == "init":
            hist = vu.KNOWN_HISTORY if a.history == "known" else json.loads(Path(a.history).read_text())
            res = init_usage(cfg, project=a.project, by=a.by, history=hist,
                             legacy_workspaces=[Path(x) for x in a.legacy])
        elif a.cmd == "joint":
            body = json.loads(Path(a.design).read_text())
            res = register_joint(cfg, body["design"], body["window"], by=a.by)
        elif a.cmd == "isolate":
            res = register_isolation(cfg, a.dimension, cfg, load(a.other_config), basis=a.basis, by=a.by)
        elif a.cmd == "evidence":
            res = independent_evidence(cfg, a.attempt_id)
        else:
            res = usage_report(cfg)
    except ExperimentError as err:
        print(json.dumps({"error": str(err)}, ensure_ascii=False))
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0
