"""Isolated model research: sample reweighting and single-factor A/B.

Every run owns one new directory. Production state is only read, and nothing
here stages a candidate or writes the factor registry.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import importlib
import json
import random
import resource
import shutil
import time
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
    out.mkdir(parents=True, exist_ok=False)
    conf = copy.deepcopy(cfg)
    for k in ("signal_dir", "report_dir", "state_dir"):
        (out / k).mkdir()
        conf["paths"][k] = str(out / k)
    src = Path(cfg["paths"]["state_dir"])
    for name in INPUTS:
        if (src / name).is_file():
            shutil.copy2(src / name, out / "state_dir" / name)
    conf["paths"]["research_root"] = str(out / "research")
    conf["paths"]["mlflow_uri"] = f"file:{out / 'mlruns'}"
    conf["paths"]["provider_uri"] = str(Path(cfg["paths"]["provider_uri"]).resolve())
    conf["research_run"] = {"run_id": out.name}
    _dump(out / "registration.json", {**reg, "protocol": PROTOCOL, "authorized_by": authorized_by,
                                      "registered_at": _now(), "data_version": data_version(conf),
                                      "trading": weekly_params(conf), "label": conf.get("label"),
                                      "segments": conf.get("segments")})
    return conf


def attempt(conf: dict[str, Any], name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run one arm and log it whatever happens."""
    out = Path(conf["paths"]["state_dir"]).parent
    log = out / "attempts.jsonl"
    n = len(log.read_text().splitlines()) + 1 if log.is_file() else 1
    t0 = time.time()
    try:
        res = {"status": "ok", **fn()}
    except Exception as e:
        res = {"status": "failed", "error": f"{type(e).__name__}:{e}"}
    res.update(arm=name, attempt=n, seconds=round(time.time() - t0, 2),
               peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({k: res.get(k) for k in ("attempt", "arm", "status", "error", "seconds", "peak_rss_kb")},
                           ensure_ascii=False) + "\n")
    _dump(out / f"arm_{name}.json", res)
    return res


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

def rank_shift(base: pd.DataFrame, other: pd.DataFrame, topk: int = 10) -> dict[str, Any]:
    """Where the ranking moved and which top names were swapped."""
    both = pd.concat([base["score"].rename("a"), other["score"].rename("b")], axis=1, join="inner").dropna()
    g = both.groupby(level="datetime")
    ra, rb = g["a"].rank(ascending=False, method="first"), g["b"].rank(ascending=False, method="first")
    bands = {"top10": ra <= 10, "11_50": (ra > 10) & (ra <= 50), "51_200": (ra > 50) & (ra <= 200),
             "rest": ra > 200}
    swaps, overlap = [], []
    for d, idx in both.groupby(level="datetime").groups.items():
        a = set(ra.loc[idx][ra.loc[idx] <= topk].index.get_level_values("instrument"))
        b = set(rb.loc[idx][rb.loc[idx] <= topk].index.get_level_values("instrument"))
        overlap.append(len(a & b) / topk)
        swaps.append({"session": str(pd.Timestamp(d).date()), "in": sorted(b - a), "out": sorted(a - b)})
    return {"sessions": len(swaps), "common_rows": int(len(both)), "base_rows": int(len(base)),
            "other_rows": int(len(other)), "topk_overlap": float(np.mean(overlap)) if overlap else None,
            "mean_rank_move": {k: float((ra - rb)[m].abs().mean()) if m.any() else None for k, m in bands.items()},
            "swaps": swaps}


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


def open_validation(conf: dict[str, Any], reg: dict[str, Any], arm: str) -> dict[str, Any]:
    """Score the one pre-selected arm on the validation window, once."""
    out = Path(conf["paths"]["state_dir"]).parent
    f = out / "validation.json"
    if f.exists():
        raise ExperimentError("validation window already used")
    res = compare(conf, pd.read_pickle(out / "pred_baseline.pkl"), pd.read_pickle(out / f"pred_{arm}.pkl"),
                  reg["validation_window"], reg)
    _dump(f, {"arm": arm, "opened_at": _now(), **res})
    return res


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
    ap.add_argument("--validate", metavar="ARM", help="open the validation window of an existing run")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    out = Path(a.out).resolve()
    if a.validate:
        conf = copy.deepcopy(cfg)
        for k in ("signal_dir", "report_dir", "state_dir"):
            conf["paths"][k] = str(out / k)
        conf["paths"].update(research_root=str(out / "research"), mlflow_uri=f"file:{out / 'mlruns'}")
        conf["research_run"] = {"run_id": out.name}
        stored = json.loads((out / "registration.json").read_text(encoding="utf-8"))
        res = open_validation(conf, stored, a.validate)
        print(json.dumps(res["denominators"]))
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
