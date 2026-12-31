"""Route 3 + capabilities #2/#6: multi-model ensemble (LGB/XGB/CatBoost/DoubleEnsemble/Linear/DNN)
with Alpha158 or Alpha360 handlers and AverageEnsemble publish.
"""

from __future__ import annotations

import gc
import importlib
import json
import os
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.production.common import ensure_qlib
from app.services.production.config import load_pipeline_config
from app.services.production.datasets import build_handler_dataset, predict_to_frame
from app.services.production.evaluation_contract import (
    InsufficientSample,
    capped_weights,
    threshold,
)
from app.services.production.hyperparam import load_applied_lgb_kwargs
from app.services.production.universe import filter_pred_tradeable


def _model_available(module_path: str, class_name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(module_path)
        getattr(mod, class_name)
        if class_name == "XGBModel":
            import xgboost  # noqa: F401
        if class_name == "CatBoostModel":
            import catboost  # noqa: F401
        if class_name in {"DNNModelPytorch", "GRUModel", "LSTMModel", "ALSTMModel"}:
            import torch  # noqa: F401
        return True, ""
    except Exception as e:
        return False, str(e)


def _normalize_score_matrix(mat: pd.DataFrame, norm: str) -> pd.DataFrame:
    """Cross-sectional per-day normalization on a [datetime x instrument] score matrix."""
    mode = (norm or "zscore").lower()
    if mode in {"zscore", "average_zscore"}:
        std = mat.std(axis=1, ddof=0).replace(0, np.nan)
        return mat.sub(mat.mean(axis=1), axis=0).div(std, axis=0)
    if mode == "clip_z":
        std = mat.std(axis=1, ddof=0).replace(0, np.nan)
        return mat.sub(mat.mean(axis=1), axis=0).div(std, axis=0).clip(-3.0, 3.0)
    if mode == "rank":
        return mat.rank(axis=1, pct=True) - 0.5
    if mode in {"rank_gauss", "valid_icir_rank_gauss"}:
        from scipy.stats import norm as sp_norm

        r = mat.rank(axis=1, pct=True).clip(0.002, 0.998)
        vals = sp_norm.ppf(r.to_numpy(dtype=float))
        return pd.DataFrame(vals, index=r.index, columns=r.columns)
    raise ValueError(f"unsupported ensemble norm: {norm}")


BLEND_PROTOCOL = "strict_intersection_v1"


class EnsembleError(ValueError):
    """The frozen ensemble cannot be reproduced on this input."""


def _coverage_block(expected, scored, seen) -> dict[str, Any]:
    exp = {str(c) for c in expected}
    inter = exp & {str(c) for c in scored}
    union = exp & {str(c) for c in seen}
    missing = sorted(exp - inter)
    return {"expected": len(exp), "union": len(union), "intersection": len(inter),
            "coverage": (len(inter) / len(exp)) if exp else 0.0,
            "missing": missing[:20], "missing_n": len(missing),
            "reason": None if exp else "empty_pool"}


def checked_floors(cfg: dict[str, Any]) -> dict[str, float | None]:
    from app.services.production.config import ConfigError, coverage_floors
    from app.services.production.fitted_state import FittedStateError

    try:
        return coverage_floors(cfg)
    except ConfigError as e:
        raise FittedStateError(str(e)) from e


def enforce_coverage(cfg: dict[str, Any], blend: dict[str, Any], pred: pd.DataFrame | None = None,
                     model_causes: dict[str, str] | None = None, *, monitor: bool = True) -> None:
    """Refuse a blend whose member or pool coverage is below the configured floor."""
    from app.services.production.fitted_state import FittedStateError

    floors = checked_floors(cfg)
    session = blend.get("session")
    pool, board = blend.get("pool"), blend.get("board")
    if blend.get("expected") == 0 or (pool is not None and pool.get("expected") == 0):
        raise FittedStateError(f"empty execution pool on {session}")
    if board is not None and board.get("expected") == 0 and (pool or {}).get("expected"):
        raise FittedStateError(f"empty tradeable board on {session}")
    if (pool is not None and pool.get("expected") and pool.get("union") == 0) or blend.get("union") == 0:
        raise FittedStateError(f"all members missed session {session}")

    if blend.get("coverage_loss"):
        floor = floors["min_member_coverage"]
        msg = f"{blend['intersection']}/{blend['union']} instruments have every member on {session}"
        if floor is None:
            _write_coverage_diagnostic(cfg, blend, "undefined")
            raise FittedStateError(f"{msg}; ensemble.min_member_coverage is undefined, diagnostic only")
        if not blend["coverage"] >= floor:
            raise FittedStateError(f"{msg}; below ensemble.min_member_coverage {floor}")
        blend["coverage_gate"] = float(floor)
    else:
        blend["coverage_gate"] = "complete"

    floor = floors["min_pool_coverage"]
    incomplete = False
    for label, block in (("pool", pool), ("board", board)):
        if not block or not block.get("expected"):
            continue
        if block["coverage"] + 1e-12 >= 1.0:
            continue
        incomplete = True
        msg = f"{label} {block['intersection']}/{block['expected']} instruments scored on {session}"
        if floor is None:
            _write_coverage_diagnostic(cfg, blend, "undefined")
            raise FittedStateError(f"{msg}; ensemble.min_pool_coverage is undefined, diagnostic only")
        if not block["coverage"] >= floor:
            raise FittedStateError(f"{msg}; below ensemble.min_pool_coverage {floor}")
    if pool is not None or board is not None or blend.get("expected") is not None:
        blend["pool_gate"] = float(floor) if floor is not None else ("incomplete" if incomplete else "complete")
    if monitor and (cfg.get("ensemble") or {}).get("coverage_monitor") is not None:
        from app.services.production import coverage_monitor

        if pred is None:
            raise FittedStateError(f"coverage monitor needs the scored frame on {session}")
        hints = model_causes if model_causes is not None else {
            c: "model_nonfinite" for c in blend.get("nonfinite_members") or []}
        d = coverage_monitor.diagnose(cfg, pred, model=hints)
        blend["coverage_check"] = d
        if d["verdict"] == "blocked":
            _write_coverage_diagnostic(cfg, blend, "blocked")
            raise FittedStateError(f"coverage anomaly on {session}: {', '.join(d['blocked'])}")


def _write_coverage_diagnostic(cfg: dict[str, Any], blend: dict[str, Any], gate: str) -> None:
    from pathlib import Path

    from app.services.production import ops_state

    state = (cfg.get("paths") or {}).get("state_dir")
    if state:
        ops_state.write(Path(state) / "last_blend_diagnostic.json", {**blend, "coverage_gate": gate})


def blend_id(weights: dict[str, float], norm: str, ema_span: int, start: str | None, pool: str | None = None) -> str:
    import hashlib

    body = json.dumps([BLEND_PROTOCOL, sorted((k, round(float(v), 12)) for k, v in weights.items()), norm,
                       int(ema_span), start, pool])
    return "bl1-" + hashlib.sha256(body.encode()).hexdigest()[:16]


def _weights(pred_map: dict[str, pd.DataFrame], weights: dict[str, float] | None) -> dict[str, float]:
    if weights is None:
        return {n: 1.0 / len(pred_map) for n in pred_map}
    missing = sorted(n for n, w in weights.items() if n not in pred_map and float(w) > 0)
    extra = sorted(set(pred_map) - set(weights))
    if missing or extra:
        raise EnsembleError(f"weights do not match members (missing {missing}, unweighted {extra}); "
                            "refuse to re-weight")
    raw = {n: float(weights[n]) for n in pred_map}
    if any(not np.isfinite(v) or v < 0 for v in raw.values()):
        raise EnsembleError("ensemble weights must be finite and non-negative")
    total = sum(raw.values())
    if total <= 0:
        raise EnsembleError("ensemble weights sum to zero")
    return {n: v / total for n, v in raw.items()}


def _day(x: Any) -> str:
    return str(pd.Timestamp(x).date())


def combine_ensemble(
    pred_map: dict[str, pd.DataFrame],
    *,
    weights: dict[str, float] | None = None,
    norm: str = "zscore",
    ema_span: int = 1,
    diagnostics: dict[str, Any] | None = None,
    scope: Any = None,
) -> pd.DataFrame:
    """Cross-sectional blend over the intersection of every positive-weight member.

    A member with no usable cross-section on any session fails the blend. An
    instrument missing one member gets no score that session, so weights are
    never redistributed per cell. ``ema_span`` is a causal EWM from the first
    session of the input; callers keep that start fixed.
    """
    if not pred_map:
        raise ValueError("empty pred_map")
    w_map = _weights(pred_map, weights)
    names = [n for n in w_map if w_map[n] > 0]

    sample = pred_map[names[0]]
    is_mi = isinstance(sample.index, pd.MultiIndex) and "datetime" in (sample.index.names or [])
    if not is_mi:
        wide = pd.concat([pred_map[n]["score"].rename(n) for n in names], axis=1).replace([np.inf, -np.inf], np.nan)
        z = (wide - wide.mean()) / wide.std(ddof=0).replace(0, np.nan)
        w = pd.Series({n: w_map[n] for n in names})
        return z.mul(w, axis=1).sum(axis=1, min_count=len(names)).dropna().to_frame(name="score").sort_index()

    mats: dict[str, pd.DataFrame] = {}
    outside: dict[str, int] = {}
    for n in names:
        sc = pred_map[n]["score"]
        if scope is not None:
            kept = scope.restrict(sc)
            outside[n] = int(len(sc) - len(kept))
            sc = kept
        mats[n] = sc.astype("float64").unstack(level="instrument").sort_index()
    index = sorted(set().union(*(m.index for m in mats.values())))
    cols = sorted(set().union(*(m.columns for m in mats.values())))
    if not index:
        raise EnsembleError("no member cross-section to blend")
    index = pd.DatetimeIndex(index)

    normed: dict[str, pd.DataFrame] = {}
    member_info: dict[str, Any] = {}
    problems: list[str] = []
    for n in names:
        raw = mats[n].reindex(index=index, columns=cols)
        fin = raw.where(np.isfinite(raw))
        n_fin = fin.notna().sum(axis=1)
        const = (n_fin > 0) & (fin.std(axis=1, ddof=0).fillna(0) <= 0)
        nm = _normalize_score_matrix(fin, norm)
        nm = nm.where(np.isfinite(nm))
        n_norm = nm.notna().sum(axis=1)
        empty = n_fin == 0
        lost = (n_norm < n_fin) & ~const
        bad = empty | const | lost | (n_norm == 0)
        for d in index[bad.to_numpy()][:5]:
            why = "no_finite_scores" if empty[d] else "constant_cross_section" if const[d] else "invalid_normalized"
            problems.append(f"{n}:{_day(d)}:{why}")
        normed[n] = nm
        member_info[n] = {
            "weight": w_map[n], "finite_raw": int(n_fin.sum()), "finite_normalized": int(n_norm.sum()),
            "last_finite_raw": int(n_fin.iloc[-1]), "last_finite_normalized": int(n_norm.iloc[-1]),
            "missing_days": int(empty.sum()), "constant_days": int(const.sum()),
            **({"outside_pool": outside[n]} if n in outside else {}),
        }
    if problems:
        raise EnsembleError("member unusable: " + ", ".join(problems[:10]))

    stack = np.stack([normed[n].to_numpy() for n in names])
    w_vec = np.array([w_map[n] for n in names])[:, None, None]
    ok = np.isfinite(stack)
    eff = (ok * w_vec).sum(axis=0)
    full = ok.all(axis=0)
    seen = ok.any(axis=0)
    blended = np.where(full, (np.where(ok, stack, 0.0) * w_vec).sum(axis=0), np.nan)
    out_mat = pd.DataFrame(blended, index=index, columns=cols)

    union_n, full_n = seen.sum(axis=1), full.sum(axis=1)
    span = int(ema_span or 1)
    if span > 1:
        # Strictly causal per-instrument EMA along datetime (past & present only)
        # ewm carries the last value through NaN; an instrument without a blended
        # score today (left the pool, no valid member) must not inherit yesterday's.
        out_mat = out_mat.ewm(span=span, min_periods=1).mean().where(out_mat.notna())
        std = out_mat.std(axis=1, ddof=0).replace(0, np.nan)
        out_mat = out_mat.sub(out_mat.mean(axis=1), axis=0).div(std, axis=0)
    out_mat = out_mat.where(np.isfinite(out_mat))

    if diagnostics is not None:
        last = seen[-1]
        diagnostics.update({
            "protocol": BLEND_PROTOCOL,
            "blend_id": blend_id(w_map, norm, span, _day(index[0]), getattr(scope, "pool", None)),
            "members": member_info, "zero_weight": sorted(n for n in w_map if w_map[n] <= 0),
            "session": _day(index[-1]), "union": int(union_n[-1]), "intersection": int(full_n[-1]),
            "coverage_loss": int(union_n[-1] - full_n[-1]),
            "coverage": float(full_n[-1] / union_n[-1]) if union_n[-1] else 0.0,
            "effective_weight_min": float(eff[-1][last].min()) if last.any() else 0.0,
            "effective_weight_mean": float(eff[-1][last].mean()) if last.any() else 0.0,
            "coverage_loss_all": int((union_n - full_n).sum()),
            "ema": {"span": span, "replay_start": _day(index[0]), "mode": "fixed_start_replay" if span > 1 else "off"},
        })
        if scope is not None:
            day = _day(index[-1])
            scored = {str(c) for c, ok in zip(out_mat.columns, full[-1]) if ok}
            seen_names = {str(c) for c, ok in zip(out_mat.columns, last) if ok}
            pool = _coverage_block(scope.members(day, tradeable_only=False), scored, seen_names)
            board = _coverage_block(scope.members(day, tradeable_only=True), scored, seen_names)
            diagnostics.update(expected=pool["expected"], pool_coverage=pool["coverage"],
                               pool=pool, board=board)
            bad = set()
            for n in names:
                sc = pred_map[n]["score"]
                row = sc[sc.index.get_level_values("datetime") == index[-1]]
                bad |= {str(c) for c, v in zip(row.index.get_level_values("instrument"), row.to_numpy(float))
                        if not np.isfinite(v)}
            if bad:
                diagnostics["nonfinite_members"] = sorted(bad)

    s = out_mat.stack().dropna().rename("score")
    s.index.names = ["datetime", "instrument"]
    if s.empty or s.index.get_level_values("datetime").max() != index[-1]:
        raise EnsembleError(f"blend has no scores on {_day(index[-1])}")
    return s.to_frame().sort_index()


def ema_extend(state: dict[str, Any] | None, blended: pd.DataFrame, *, identity: str, span: int,
               ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Advance an adjusted EWM incrementally; equivalent to a full replay with the same identity."""
    if state is not None and state.get("identity") != identity:
        raise EnsembleError("EMA state belongs to another blend; replay from the fixed start")
    decay = 1.0 - 2.0 / (span + 1.0)
    num = dict((state or {}).get("num") or {})
    den = dict((state or {}).get("den") or {})
    rows = []
    for _, row in blended.iterrows():
        for k in list(num):
            num[k] *= decay
            den[k] *= decay
        cur = {}
        for k, v in row.items():
            if np.isfinite(v):
                num[k] = num.get(k, 0.0) + float(v)
                den[k] = den.get(k, 0.0) + 1.0
                cur[k] = num[k] / den[k]
        rows.append(pd.Series(cur, index=blended.columns, dtype=float))
    out = pd.DataFrame(rows, index=blended.index)
    return out, {"identity": identity, "num": num, "den": den}


def member_drift(pred_map: dict[str, pd.DataFrame], weights: dict[str, float] | None = None,
                 window: int = 20) -> dict[str, Any]:
    """Descriptive per-member drift on the last session; never changes weights."""
    names = [n for n in pred_map if weights is None or float(weights.get(n, 0)) > 0]
    long = pd.concat({n: pred_map[n]["score"].astype(float) for n in names}, axis=1)
    days = long.index.get_level_values("datetime")
    tail = sorted(days.unique())[-window:]
    long = long[days.isin(tail)]
    last = long.xs(tail[-1], level="datetime")
    out: dict[str, Any] = {"session": _day(tail[-1]), "window": len(tail), "members": {}}
    for n in names:
        v = last[n].replace([np.inf, -np.inf], np.nan)
        f = v.dropna()
        daily = long[n].groupby(level="datetime").std()
        out["members"][n] = {
            "mean": float(f.mean()) if len(f) else None, "std": float(f.std(ddof=0)) if len(f) else None,
            "q": [float(x) for x in f.quantile([0.1, 0.5, 0.9])] if len(f) else None,
            "missing_rate": float(v.isna().mean()),
            "dispersion_vs_window": float(daily.iloc[-1] / daily.mean()) if daily.mean() > 0 else None,
        }
    corr = last.corr(method="spearman") if len(names) > 1 else None
    out["rank_corr"] = {a: {b: None if pd.isna(corr.loc[a, b]) else round(float(corr.loc[a, b]), 4)
                            for b in names if b != a} for a in names} if corr is not None else {}
    return out


def average_ensemble(
    pred_map: dict[str, pd.DataFrame],
    *,
    weights: dict[str, float] | None = None,
    norm: str = "zscore",
    ema_span: int = 1,
) -> pd.DataFrame:
    """qlib.model.ens.ensemble.AverageEnsemble equivalent (supports rank_gauss + weights + EMA)."""
    if not pred_map:
        raise ValueError("empty pred_map")
    if len(pred_map) == 1 and norm in {"zscore", "average_zscore"} and int(ema_span or 1) <= 1:
        return next(iter(pred_map.values())).copy()
    return combine_ensemble(pred_map, weights=weights, norm=norm, ema_span=ema_span)


def _ensemble_blend_params(cfg: dict[str, Any]) -> tuple[str, int, str, float, float, float]:
    ens_cfg = cfg.get("ensemble") or {}
    method = str(ens_cfg.get("method") or "average_zscore").lower()
    norm = str(ens_cfg.get("norm") or ("rank_gauss" if "rank_gauss" in method else "zscore")).lower()
    ema_span = int(ens_cfg.get("ema_span") or 1)
    weight_mode = str(
        ens_cfg.get("weight_mode") or ("valid_icir" if "valid_icir" in method else "equal")
    ).lower()
    temp = float(ens_cfg.get("weight_temperature") or 0.05)
    min_w = threshold(ens_cfg, "min_model_weight", 0.05)
    max_w = threshold(ens_cfg, "max_model_weight", 0.35)
    return norm, ema_span, weight_mode, temp, min_w, max_w


def compute_valid_icir_weights(
    cfg: dict[str, Any],
    dataset,
    valid_pred_map: dict[str, pd.DataFrame],
    *,
    temperature: float = 0.05,
    min_weight: float = 0.05,
    max_weight: float = 0.35,
    valid_segment: list[str] | tuple[str, str] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute strictly out-of-sample model weights from valid-segment eval-universe main-board ICIR.

    ``valid_segment``: the effective (label-truncated) valid window the dataset used.
    Raises ``InsufficientSample`` (labels unreadable, a member with too few days, no
    positive ICIR) or ``ValueError`` (bounds infeasible) rather than defaulting to
    equal or zero-IC weights.
    """
    names = list(valid_pred_map.keys())
    if not names:
        return {}, {}
    from app.services.production.evaluation_contract import check_weights, normalize_index
    from app.services.production.universe import ExecutionScope, scopes

    segs = cfg.get("segments") or {}
    v_start, v_end = (str(x) for x in (valid_segment or segs.get("valid", ["2024-01-01", "2024-12-31"])))
    scope = ExecutionScope.from_cfg(cfg)
    vmaps = {n: normalize_index(valid_pred_map[n]) for n in names}
    first = vmaps[names[0]].index.get_level_values("datetime")
    lo = max(v_start, str(first.min().date()))
    hi = min(v_end, str(first.max().date()))
    days = sorted({str(d.date()) for d in first.unique() if lo <= str(d.date()) <= hi})
    known = scope.verified and bool(days) and not any(scope.unknown_on(d) for d in (days[0], days[-1]))
    try:
        from qlib.data import D

        pool = sorted(c for c, v in scope.spans.items() if (c in scope._ok and any(a <= hi and b >= lo for a, b in v))) \
            if known else D.instruments(scopes(cfg)["label_pool"])
        lbl = D.features(pool, [cfg["label"]["expression"]], start_time=lo, end_time=hi)
        lbl = normalize_index(lbl.iloc[:, 0]).astype(float)
        source = "provider"
    except Exception as e:
        lbl = _proven_backup_labels(cfg, dataset, lo, hi)
        source = "dataset_raw"
        if lbl is None:
            raise InsufficientSample(f"valid labels unavailable: {e}") from e
    lbl = lbl.where(np.isfinite(lbl))
    if known:
        E = scope.table(days)
    else:
        E = normalize_index(filter_pred_tradeable(vmaps[names[0]], cfg)).index
        E = E[E.get_level_values("datetime").isin(pd.DatetimeIndex(days))]
    common = E
    scores = {}
    for n in names:
        x = vmaps[n]["score"].astype(float)
        x = x[np.isfinite(x.to_numpy())]
        scores[n] = x
        common = common.intersection(x.index)
    y = lbl.reindex(common).dropna()
    lbl_mb = y.unstack(level="instrument").sort_index()
    sample = {"expected": int(len(E)), "finite_all_members": int(len(common)), "labeled": int(len(y)),
              "window": [lo, hi], "label_source": source, "scope_id": scope.scope_id,
              "membership": "verified" if known else "observed_cross_section"}

    metrics: dict[str, dict[str, float]] = {}
    icirs: list[float] = []
    for n in names:
        b = lbl_mb
        a = scores[n].reindex(y.index).unstack(level="instrument").reindex(index=b.index, columns=b.columns)
        keep = (a.notna() & b.notna()).sum(axis=1) >= 20
        a, b = a[keep], b[keep]
        if len(a) < 10:
            raise InsufficientSample(f"{n}: only {len(a)} valid days with >=20 labeled names")
        am = a.where(b.notna())
        bm = b.where(a.notna())
        ac = am.sub(am.mean(axis=1), axis=0)
        bc = bm.sub(bm.mean(axis=1), axis=0)
        denom = np.sqrt((ac**2).sum(axis=1) * (bc**2).sum(axis=1)).replace(0, np.nan)
        ic_s = ((ac * bc).sum(axis=1) / denom).dropna()
        ar = am.rank(axis=1)
        br = bm.rank(axis=1)
        arc = ar.sub(ar.mean(axis=1), axis=0)
        brc = br.sub(br.mean(axis=1), axis=0)
        rdenom = np.sqrt((arc**2).sum(axis=1) * (brc**2).sum(axis=1)).replace(0, np.nan)
        ric_s = ((arc * brc).sum(axis=1) / rdenom).dropna()

        if len(ic_s) < 10:
            raise InsufficientSample(f"{n}: only {len(ic_s)} valid days with a defined IC")
        ic_m = float(ic_s.mean())
        ic_sd = float(ic_s.std())
        if not ic_sd > 1e-12:
            raise InsufficientSample(f"{n}: valid ICIR undefined")
        icir = ic_m / ic_sd
        ric_m = float(ric_s.mean()) if len(ric_s) else 0.0
        ric_sd = float(ric_s.std()) if len(ric_s) > 1 else 0.0
        ricir = ric_m / ric_sd if ric_sd > 1e-12 else 0.0
        metrics[n] = {
            "ic": round(ic_m, 6),
            "icir": round(icir, 6),
            "rank_ic": round(ric_m, 6),
            "rank_icir": round(ricir, 6),
            "n_days": int(len(ic_s)),
        }
        icirs.append(max(icir, 0.0))

    if sum(icirs) <= 1e-12:
        raise InsufficientSample(f"no member has positive valid ICIR: {metrics}")
    weights = capped_weights(
        dict(zip(names, icirs)), temperature=max(float(temperature), 1e-4),
        min_weight=min_weight, max_weight=max_weight,
    )
    bad = check_weights(weights, min_weight=min_weight, max_weight=max_weight, members=names)
    if bad:
        raise ValueError(f"invalid valid weights: {bad}")
    for m in metrics.values():
        m["sample"] = sample
    return weights, metrics


def _proven_backup_labels(cfg, dataset, lo: str, hi: str) -> pd.Series | None:
    """Raw dataset labels only when pool, expression and window provably match."""
    from app.services.production.evaluation_contract import normalize_index
    from app.services.production.universe import scopes

    try:
        h = dataset.handler
        label_exprs = h.data_loader.fields["label"][0]
        if list(label_exprs) != [cfg["label"]["expression"]] or str(h.instruments) != str(scopes(cfg)["label_pool"]):
            return None
        seg = dataset.segments["valid"]
        if str(pd.Timestamp(seg[0]).date()) > lo or str(pd.Timestamp(seg[1]).date()) < hi:
            return None
        y_df = dataset.prepare("valid", col_set="label", data_key="raw")
        y = normalize_index((y_df.iloc[:, 0] if isinstance(y_df, pd.DataFrame) else y_df).astype(float))
        d = y.index.get_level_values("datetime")
        return y[(d >= pd.Timestamp(lo)) & (d <= pd.Timestamp(hi))]
    except Exception:
        return None


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_pickle(path: Path, obj: Any) -> None:
    _atomic_write_bytes(path, pickle.dumps(obj))


def _atomic_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _model_staging_dir(signal_dir: Path, kind: str) -> Path:
    from app.services.production.scratch import _pid_alive

    root = signal_dir / ".staging"
    if root.is_dir():
        for d in root.iterdir():
            try:
                pid = int(d.name.rsplit("_", 1)[-1])
            except ValueError:
                continue
            if d.is_dir() and pid != os.getpid() and not _pid_alive(pid):
                shutil.rmtree(d, ignore_errors=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S%f")
    p = root / f"models_{kind.lower()}_{stamp}_{os.getpid()}"
    p.mkdir(parents=True, exist_ok=False)
    return p


DIRECT_PUBLISH_REFUSED = ("training only stages candidates; use `candidates submit <id>` and, after "
                          "forward validation, `candidates approve <id> <approver> <acceptance_version>`")


def train_and_publish(
    cfg: dict[str, Any] | None = None,
    *,
    dataset_kind: str | None = None,
    publish: bool = False,
    model_names: list[str] | None = None,
    instruments: str | None = None,
    label: dict[str, Any] | None = None,
    source: str = "train",
) -> dict[str, Any]:
    """Train one ensemble and freeze it as a candidate; the live signal is never touched."""
    if publish:
        raise ValueError(DIRECT_PUBLISH_REFUSED)
    cfg = dict(cfg or load_pipeline_config())
    if label:
        cfg = {**cfg, "label": {**(cfg.get("label") or {}), **label}}
    caps = cfg.get("capabilities") or {}
    kind = dataset_kind or caps.get("dataset") or "Alpha158"
    applied = load_applied_lgb_kwargs(cfg)
    want = {n.lower() for n in model_names} if model_names else None
    research = want is not None or bool(label)

    from qlib.workflow import R

    ensure_qlib(cfg)
    built = build_handler_dataset(cfg, dataset_kind=kind, instruments=instruments)
    signal_dir = Path(cfg["paths"]["signal_dir"])
    model_dir = _model_staging_dir(signal_dir, kind)
    try:
        meta = _train_into_staging(
            cfg,
            R=R,
            built=built,
            kind=kind,
            applied=applied,
            want=want,
            model_dir=model_dir,
            source=source,
            research=research,
        )
    finally:
        if model_dir.exists():
            shutil.rmtree(model_dir, ignore_errors=True)
    return meta


def _train_into_staging(
    cfg: dict[str, Any],
    *,
    R: Any,
    built: dict[str, Any],
    kind: str,
    applied: dict[str, Any] | None,
    want: set[str] | None,
    model_dir: Path,
    source: str = "train",
    research: bool = False,
) -> dict[str, Any]:
    from app.services.production import fitted_state as fs

    dataset = built["dataset"]
    end = built["end"]
    schema = fs.feature_schema(dataset.handler)
    pred_map: dict[str, pd.DataFrame] = {}
    valid_pred_map: dict[str, pd.DataFrame] = {}
    member_features: dict[str, int | None] = {}
    trained: list[str] = []
    skipped: list[str] = []

    exp_name = cfg["ensemble"]["experiment_name"]
    with R.start(experiment_name=exp_name):
        for spec in cfg["ensemble"]["models"]:
            if want is not None and spec["name"].lower() not in want:
                skipped.append(f"{spec['name']}:not_selected")
                continue
            if not spec.get("enabled", True):
                skipped.append(f"{spec['name']}:disabled")
                continue
            ok, reason = _model_available(spec["module_path"], spec["class"])
            if not ok:
                skipped.append(f"{spec['name']}:unavailable:{reason}")
                continue
            mod = importlib.import_module(spec["module_path"])
            cls = getattr(mod, spec["class"])
            kwargs = dict(spec.get("kwargs") or {})
            if spec["name"] == "lightgbm" and applied:
                kwargs.update(applied)
                kwargs.setdefault("loss", "mse")
            # DNN input dim must match handler feature width (Alpha158 / Promoted / 360)
            if spec["class"] == "DNNModelPytorch":
                pt = dict(kwargs.get("pt_model_kwargs") or {})
                if kind.lower() in {"alpha360", "360"}:
                    pt["input_dim"] = 360
                else:
                    try:
                        feat_df = dataset.prepare("train", col_set="feature", data_key="infer")
                        pt["input_dim"] = int(feat_df.shape[1])
                    except Exception:
                        pt["input_dim"] = 158 + len(built.get("extra_features") or [])
                kwargs["pt_model_kwargs"] = pt
                kwargs.setdefault("GPU", -1)
                # torch>=2.6 defaults weights_only=True; qlib checkpoint load needs False
                import os
                import tempfile

                import torch

                _orig_load = torch.load

                def _torch_load(*args, **kw):
                    kw.setdefault("weights_only", False)
                    return _orig_load(*args, **kw)

                torch.load = _torch_load  # type: ignore[assignment]
            try:
                model = cls(**kwargs)
                if spec["class"] == "DNNModelPytorch":
                    # Pre-seed checkpoint so restore never hits an empty tempfile when
                    # valid loss never beats +inf (NaN path) under newer torch.
                    fd, ckpt = tempfile.mkstemp(suffix=".pt")
                    os.close(fd)
                    torch.save(model.dnn_model.state_dict(), ckpt)
                    try:
                        model.fit(dataset, save_path=ckpt)
                    finally:
                        try:
                            os.remove(ckpt)
                        except OSError:
                            pass
                else:
                    model.fit(dataset)
                pred = predict_to_frame(model, dataset, segment="test")
                try:
                    valid_pred_map[spec["name"]] = predict_to_frame(model, dataset, segment="valid")
                except Exception:
                    pass
            except Exception as e:
                skipped.append(f"{spec['name']}:fit_error:{e}")
                continue
            member_features[spec["name"]] = fs.check_member_schema(spec["name"], model, schema)
            pred_map[spec["name"]] = pred
            trained.append(spec["name"])
            with (model_dir / f"{spec['name']}.pkl").open("wb") as mf:
                pickle.dump(model, mf)
            R.save_objects(**{f"pred_{spec['name']}.pkl": pred})
            # Release fitted tree/model buffers before fitting the next model to cut peak RAM
            del model
            gc.collect()

        if not trained:
            raise RuntimeError(f"no model trained; live models left untouched: {skipped}")

        norm, ema_span, weight_mode, w_temp, min_w, max_w = _ensemble_blend_params(cfg)
        ens_weights: dict[str, float] | None = None
        valid_metrics: dict[str, dict[str, float]] = {}
        weight_fallback = None
        missing_valid = sorted(set(trained) - set(valid_pred_map))
        if weight_mode == "valid_icir" and len(trained) >= 2 and missing_valid:
            weight_fallback = f"equal_weights:no_valid_pred:{missing_valid}"
        elif weight_mode == "valid_icir" and len(valid_pred_map) >= 2:
            try:
                ens_weights, valid_metrics = compute_valid_icir_weights(
                    cfg,
                    dataset,
                    valid_pred_map,
                    temperature=w_temp,
                    min_weight=min_w,
                    max_weight=max_w,
                    valid_segment=(built.get("segments") or {}).get("valid"),
                )
            except ValueError as e:
                weight_fallback = f"equal_weights:{e}"
        from app.services.production.online import blend_scope
        from app.services.production.universe import ExecutionScope, scopes

        blend: dict[str, Any] = {}
        ens = combine_ensemble(pred_map, weights=ens_weights, norm=norm, ema_span=ema_span, diagnostics=blend,
                               scope=blend_scope(cfg, end))
        exec_scope = ExecutionScope.from_cfg(cfg)
        ens_tradeable = exec_scope.restrict(ens) if exec_scope.verified else filter_pred_tradeable(ens, cfg)
        R.save_objects(**{"pred.pkl": ens, "pred_tradeable.pkl": ens_tradeable})
        recorder = R.get_recorder()
        try:
            run_id = recorder.id
        except Exception:
            run_id = None

    manifest = fs.write_manifest(
        model_dir,
        dataset=dataset,
        member_features=member_features,
        kind=kind,
        built=built,
        label=cfg["label"],
        ensemble={"norm": norm, "ema_span": ema_span, "weight_mode": weight_mode, "weights": ens_weights},
        run_id=run_id,
    )

    tag = kind.lower().replace("alpha", "a")

    asof = None
    if isinstance(ens.index, pd.MultiIndex):
        asof = str(pd.Timestamp(ens.index.get_level_values("datetime").max()).date())

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta = {
        "trained_at": manifest["created_at"],
        "generated_at": now,
        "model_data_cutoff": built.get("model_data_cutoff"),
        "extra_feature_ids": built.get("extra_feature_ids") or {},
        "blend": blend,
        "train_data_version": (built.get("task_manifest") or {}).get("data_version"),
        "task_key": (built.get("task_manifest") or {}).get("cache_key"),
        "asof": asof,
        "calendar_end": end,
        "dataset": kind,
        "handler_class": built.get("handler_class"),
        "extra_features": built.get("extra_features") or [],
        "instruments": built.get("instruments"),
        "scope": {**scopes(cfg), "train_pool": built.get("instruments"), "execution": exec_scope.describe()},
        "weight_bounds": [min_w, max_w],
        "label": cfg["label"],
        "segments": built.get("segments"),
        "time_contract": built.get("time_contract"),
        "publish": False,
        "lgb_kwargs_applied": applied or None,
        "trained_models": trained,
        "skipped_models": skipped,
        "ensemble_method": cfg["ensemble"].get("method"),
        "ensemble_norm": norm,
        "ensemble_ema_span": ema_span,
        "ensemble_weight_mode": weight_mode,
        "ensemble_weights": ens_weights,
        "ensemble_weight_fallback": weight_fallback,
        "valid_model_metrics": valid_metrics or None,
        "experiment_name": exp_name,
        "run_id": run_id,
        "mlflow_uri": (cfg.get("paths") or {}).get("mlflow_uri"),
        "n_rows": int(len(ens)),
        "n_tradeable_rows": int(len(ens_tradeable)),
        "fitted_state": {
            "mode": "pinned",
            "fingerprint": manifest["fitted_fingerprint"],
            "members_digest": manifest["members_digest"],
            "feature_schema_sha256": manifest["feature_schema"]["sha256"],
            "members": sorted(manifest["members"]),
        },
    }
    # Stamp current train evidence even if process later overwrites signal meta elsewhere.
    meta["feature_dim_hint"] = (
        360
        if str(kind).lower() in {"alpha360", "360"}
        else 158 + len(meta["extra_features"])
    )
    from app.services.production.candidates import stage

    meta = stage(cfg, ens, meta, source=f"{source}_{tag}", models=model_dir, move_models=True, research=research)
    text = json.dumps(meta, ensure_ascii=False, indent=2)
    name = f"last_train_{tag}{'_research' if research else ''}.json"
    _atomic_text(Path(cfg["paths"]["state_dir"]) / name, text)
    return meta


def alpha360_instruments(cfg: dict[str, Any]) -> str | None:
    """Alpha360 universe override; 360-dim CSI800 matrices exceed RAM on a 30GB CPU host."""
    a360 = (cfg.get("capabilities") or {}).get("alpha360") or {}
    inst = a360.get("instruments")
    return str(inst) if inst else None


def train_alpha360(cfg: dict[str, Any] | None = None, *, publish: bool = False) -> dict[str, Any]:
    """Explicit Alpha360 training entry (capability #2)."""
    cfg = cfg or load_pipeline_config()
    return train_and_publish(
        cfg,
        dataset_kind="Alpha360",
        publish=publish,
        instruments=alpha360_instruments(cfg),
    )
