"""Zero-lookahead industry-relative & microstructure factor evaluator.

Computes cross-sectional industry-relative factors using local Qlib daily bins
and the cached EastMoney L2 industry map (`industry_map.json`), then validates
every candidate under strict dual-window (40d + 252d) IC / RankIC / ICIR gates
and checks orthogonal correlation against the live Dream-5 production signal.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.industry_service import get_industry, load_industry_map, normalize_instrument
from app.services.production.common import ensure_qlib
from app.services.production.config import load_pipeline_config

# Qlib-expression microstructure candidates (zero lookahead — strictly past/current bars)
QLIB_MICROSTRUCTURE_CANDIDATES: list[dict[str, str]] = [
    {
        "name": "neg_intraday_range_10",
        "expression": "0 - Mean(($high - $low) / ($close + 1e-12), 10)",
        "description": "10日低振幅稳态因子（剔除高噪音剧烈波动）",
    },
    {
        "name": "neg_gap_noise_5",
        "expression": "0 - Mean(Abs($open / (Ref($close, 1) + 1e-12) - 1), 5)",
        "description": "5日低隔夜跳空噪声因子",
    },
    {
        "name": "lower_shadow_5",
        "expression": "Mean((Less($open, $close) - $low) / ($high - $low + 1e-12), 5)",
        "description": "5日平均下影线承接强度",
    },
    {
        "name": "neg_pv_corr_10",
        "expression": "0 - Corr($close / (Ref($close, 1) + 1e-12) - 1, $volume / (Mean($volume, 10) + 1e-12), 10)",
        "description": "10日量价相关性取反（量价背离反转）",
    },
    {
        "name": "neg_close_pos_10",
        "expression": "0 - Mean(($close - $low) / ($high - $low + 1e-12), 10)",
        "description": "10日收盘价在日内区间位置取反（尾盘低吸特征）",
    },
]


def compute_industry_relative_frame(
    panel: pd.DataFrame,
    industry_map: dict[str, dict[str, str]],
) -> dict[str, pd.Series]:
    """Pure causal computation of L2 industry-relative & industry momentum factors.

    Expects `panel` indexed by `(instrument, datetime)` with columns `close`, `volume`.
    Returns a dict of `factor_name -> Series` indexed by `(instrument, datetime)`.
    """
    df = panel.sort_index().copy()
    insts = df.index.get_level_values(0)
    l2_map = {inst: get_industry(str(inst), industry_map)["l2"] for inst in insts.unique()}
    df["l2"] = [l2_map[i] for i in insts]

    g_inst = df.groupby(level=0)
    df["ret_5"] = g_inst["close"].pct_change(5, fill_method=None)
    df["ret_20"] = g_inst["close"].pct_change(20, fill_method=None)
    vol_mean20 = g_inst["volume"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    vol_std20 = g_inst["volume"].transform(lambda s: s.rolling(20, min_periods=10).std())
    df["vol_z20"] = (df["volume"] - vol_mean20) / (vol_std20 + 1e-12)

    dt_level = df.index.get_level_values(1)
    g_dt_l2 = df.groupby([dt_level, df["l2"]])

    ind_ret5 = g_dt_l2["ret_5"].transform("median")
    ind_ret20 = g_dt_l2["ret_20"].transform("median")
    ind_volz = g_dt_l2["vol_z20"].transform("mean")

    rel_ret5 = df["ret_5"] - ind_ret5
    rel_ret20 = df["ret_20"] - ind_ret20
    rel_volz = df["vol_z20"] - ind_volz

    return {
        "ind_rel_ret_5d": rel_ret5,
        "ind_rel_rev_5d": -rel_ret5,
        "ind_rel_ret_20d": rel_ret20,
        "ind_rel_rev_20d": -rel_ret20,
        "ind_mom_20d": ind_ret20,
        "ind_rel_neg_vol_z_20d": -rel_volz,
    }


def evaluate_factor_dual_window(
    factor: pd.Series,
    label: pd.Series,
    *,
    short_days: int = 40,
    long_days: int = 252,
    min_ic_long: float = 0.010,
    min_icir_long: float = 0.15,
    min_ic_short: float = 0.005,
    champion_pred: pd.Series | None = None,
) -> dict[str, Any]:
    """Evaluate a factor Series against label over 40d & 252d windows."""
    joined = pd.concat({"factor": factor, "label": label}, axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if joined.empty:
        return {"passed": False, "reason": "empty_overlap"}

    # Ensure datetime is level 1 or extract by name
    dt_level = "datetime" if "datetime" in joined.index.names else 1
    daily_ic: list[tuple[pd.Timestamp, float, float, int]] = []
    for dt, grp in joined.groupby(level=dt_level):
        if len(grp) < 30:
            continue
        ic = grp["factor"].corr(grp["label"], method="pearson")
        ric = grp["factor"].corr(grp["label"], method="spearman")
        if pd.notna(ic) and pd.notna(ric):
            daily_ic.append((pd.Timestamp(dt), float(ic), float(ric), len(grp)))

    if len(daily_ic) < 30:
        return {"passed": False, "reason": "too_few_days", "n_days": len(daily_ic)}

    daily_ic.sort(key=lambda x: x[0])
    ic_df = pd.DataFrame(daily_ic, columns=["date", "ic", "rank_ic", "n"])

    def _ratio(x: pd.Series) -> float | None:
        v = float(x.std(ddof=1)) if len(x) >= 2 else 0.0
        return round(float(x.mean()) / v, 4) if v > 1e-12 else None

    def _stats(sub: pd.DataFrame) -> dict[str, Any]:
        return {
            "n_days": int(len(sub)),
            "ic_mean": round(float(sub["ic"].mean()), 5),
            "icir": _ratio(sub["ic"]),
            "rank_ic_mean": round(float(sub["rank_ic"].mean()), 5),
            "rank_icir": _ratio(sub["rank_ic"]),
        }

    long_sub = ic_df.tail(long_days)
    short_sub = ic_df.tail(short_days)
    s_long = _stats(long_sub)
    s_short = _stats(short_sub)
    if s_long["icir"] is None:
        return {"passed": False, "reason": "icir_undefined", "long_252d": s_long, "short_40d": s_short}

    corr_with_champ = None
    if champion_pred is not None and not champion_pred.empty:
        try:
            f_swap = factor.copy()
            if f_swap.index.names != champion_pred.index.names:
                f_swap = f_swap.swaplevel(0, 1).sort_index()
            ov = pd.concat({"f": f_swap, "c": champion_pred}, axis=1).dropna()
            if len(ov) >= 200:
                c_vals = [
                    grp["f"].corr(grp["c"], method="spearman")
                    for _, grp in ov.groupby(level=0)
                    if len(grp) >= 30
                ]
                c_vals = [x for x in c_vals if pd.notna(x)]
                if c_vals:
                    corr_with_champ = round(float(np.mean(c_vals)), 4)
        except Exception:
            corr_with_champ = None

    passed = (
        s_long["ic_mean"] >= min_ic_long
        and s_long["icir"] >= min_icir_long
        and s_short["ic_mean"] >= min_ic_short
    )
    return {
        "passed": bool(passed),
        "long_252d": s_long,
        "short_40d": s_short,
        "corr_with_champion": corr_with_champ,
        "reason": "ok" if passed else "dual_window_gate_failed",
    }


def run_industry_and_microstructure_gate(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run full empirical dual-window gate on industry-relative & microstructure factors."""
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.data import D

    cal = D.calendar()
    lookback = 310
    from app.services.production.factor_contract import validate_factor
    from app.services.production.factor_promote import data_version, quarantine_reason
    from app.services.production.time_contract import label_future_offsets

    label_expr = cfg["label"]["expression"]
    horizon = label_future_offsets(label_expr)[1]
    if len(cal) <= horizon + 30:
        return {"ok": False, "error": "calendar too short"}
    end = str(pd.Timestamp(cal[-1 - horizon]).date())
    start = str(pd.Timestamp(cal[-min(len(cal), lookback + horizon)]).date())
    instruments = D.instruments(cfg["market"]["instruments"])

    base_df = D.features(
        instruments,
        ["$close", "$volume", label_expr],
        start_time=start,
        end_time=end,
        freq="day",
    )
    if base_df is None or base_df.empty:
        return {"ok": False, "error": "empty_qlib_panel"}

    base_df.columns = ["close", "volume", "label"]
    # Keep main-board instruments only to match live universe
    inst_idx = base_df.index.get_level_values(0)
    mb_mask = [normalize_instrument(str(i))[2:4] in {"60", "00"} for i in inst_idx]
    base_df = base_df.loc[mb_mask]

    ind_map, _ = load_industry_map(auto_refresh=False)
    ind_factors = compute_industry_relative_frame(base_df[["close", "volume"]], ind_map)

    champ_series = None
    from app.services.production.publication import current_signal_paths

    p_trade = current_signal_paths(cfg)["tradeable"]
    if p_trade.exists():
        try:
            pobj = pd.read_pickle(p_trade)
            champ_series = pobj["score"] if isinstance(pobj, pd.DataFrame) else pobj
        except Exception:
            champ_series = None

    results: list[dict[str, Any]] = []
    for name, ser in ind_factors.items():
        ev = evaluate_factor_dual_window(ser, base_df["label"], champion_pred=champ_series)
        results.append({"name": name, "family": "industry_relative", "expression": None, **ev,
                        "usage": "research_only", "limitation": "industry map is a current snapshot, not point-in-time"})

    # Also test Qlib-expression microstructure candidates
    for cand in QLIB_MICROSTRUCTURE_CANDIDATES:
        try:
            spec = validate_factor(cand["expression"])
            held = quarantine_reason(cfg, cand["name"], spec.expression)
            if held:
                results.append({"name": cand["name"], "family": "qlib_microstructure", "factor_id": spec.factor_id,
                                "passed": False, "reason": held})
                continue
            fdf = D.features(
                instruments,
                [cand["expression"], label_expr],
                start_time=start,
                end_time=end,
                freq="day",
            )
            if fdf is None or fdf.empty:
                continue
            fdf.columns = ["factor", "label"]
            i_idx = fdf.index.get_level_values(0)
            m_mask = [normalize_instrument(str(i))[2:4] in {"60", "00"} for i in i_idx]
            fdf = fdf.loc[m_mask]
            ev = evaluate_factor_dual_window(fdf["factor"], fdf["label"], champion_pred=champ_series)
            results.append(
                {
                    "name": cand["name"],
                    "family": "qlib_microstructure",
                    "expression": cand["expression"],
                    "factor_id": spec.factor_id,
                    "description": cand["description"],
                    **ev,
                }
            )
        except Exception as exc:
            results.append({"name": cand["name"], "family": "qlib_microstructure", "passed": False, "reason": str(exc)})

    results.sort(key=lambda r: ((r.get("long_252d") or {}).get("icir") if (r.get("long_252d") or {}).get("icir")
                                is not None else -99.0), reverse=True)
    out = {
        "ok": True,
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "window": {"start": start, "end": end},
        "window_note": "short window is a subset of the long window",
        "data_version": data_version(cfg),
        "passed": [r for r in results if r.get("passed")],
        "all_candidates": results,
    }
    report_path = Path(cfg["paths"]["report_dir"]) / "industry_factors_gate.json"
    report_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
