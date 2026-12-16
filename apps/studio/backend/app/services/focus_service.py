"""特别关注：当日龙头（临时）+ 固定自选每日分析；权限外不展示。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import threading
from concurrent.futures import ThreadPoolExecutor, wait

from app.services.board_cache import (
    cache_begin_refresh,
    cache_end_refresh,
    cache_get,
    cache_set,
)
from app.services.decision_service import load_latest_day_scores
from app.services.ensemble_lite import evaluate_from_closes, price_position_52w
from app.services.leader_service import (
    _board_label,
    _fetch_sina_quote,
    _fetch_sina_quotes_many,
    _is_a_share,
    _is_main_board,
    _ma_bias,
    _safe_ret,
    _tradeable_for_user,
    get_leader_board,
)
from app.services.market_state import get_market_state
from app.services.money_flow import fetch_money_flow
from app.services.prediction_tracker import (
    append_predictions,
    backfill_prediction_outcomes,
    learning_stats,
)
from app.services.probability_calibrate import calibrate_from_percentile
from app.services.relative_strength import compute_relative_strength, load_benchmark_closes
from app.services.retrospective import evaluate_score_retrospective
from app.services.rule_health import qlib_top_rule_health
from app.services.short_horizon import estimate_next_day_up_probability
from app.services.signal_gate import resolve_action
from app.services.trading_constraints import evaluate_constraints
from app.services.watchlist_store import list_watchlist, prune_non_tradeable


def _percentile(score: float, all_scores: list[float]) -> float:
    if not all_scores:
        return 50.0
    arr = np.asarray(all_scores, dtype=float)
    return float((arr < score).mean() * 100.0)


def _qlib_bias(percentile: float | None) -> str:
    if percentile is None:
        return "missing"
    if percentile >= 70:
        return "up"
    if percentile <= 30:
        return "down"
    return "flat"


def _bias_label(bias: str) -> str:
    return {"up": "相对偏强", "down": "相对偏弱", "flat": "截面中性", "missing": "无模型分"}.get(
        bias, "未知"
    )


def _build_advice(
    name: str,
    stance: str,
    gate: dict[str, Any],
    horizon: dict[str, Any],
    pct: float | None,
    ma5: float | None,
    rs_label: str | None,
    mf_label: str | None,
    mkt_label: str | None,
) -> str:
    parts = [f"【{name}】主结论 {stance}（{gate.get('detail')}）"]
    if mkt_label:
        parts.append(mkt_label)
    if pct is not None:
        parts.append(f"Qlib 池内分位 {pct:.0f}%")
    if horizon.get("headline"):
        parts.append(horizon["headline"])
    if rs_label:
        parts.append(rs_label)
    if mf_label:
        parts.append(mf_label)
    if ma5 is not None:
        if abs(ma5) <= 0.02:
            parts.append("贴近 MA5，符合回踩观察")
        elif ma5 > 0.05:
            parts.append("远离 MA5，不追高")
        elif ma5 < -0.03:
            parts.append("跌破 MA5，先看能否收回")
    parts.append("研究参考，非投资建议")
    return "；".join(parts) + "。"


def _load_focus_snapshot(asof: str, instruments: list[str]) -> dict[str, pd.DataFrame]:
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D
    from app.core.config import DEFAULT_QLIB_DATA_PATH

    qlib.init(provider_uri=DEFAULT_QLIB_DATA_PATH, region=REG_CN)
    fields = ["$close", "$open", "$high", "$low", "$volume", "$change"]
    start = (pd.Timestamp(asof) - pd.Timedelta(days=420)).strftime("%Y-%m-%d")
    df = D.features(instruments, fields, start_time=start, end_time=asof, freq="day")
    out: dict[str, pd.DataFrame] = {}
    if df is None or df.empty:
        return out
    if isinstance(df.index, pd.MultiIndex):
        for inst, g in df.groupby(level=0):
            out[str(inst)] = g.droplevel(0).sort_index()
    return out


def _analyze_one(
    *,
    inst: str,
    name_hint: str,
    tag: str,
    source: str,
    removable: bool,
    is_today_leader: bool,
    leader_rank: int | None,
    scores: dict[str, float],
    all_score_vals: list[float],
    snaps: dict[str, pd.DataFrame],
    bench: pd.Series | None,
    market: dict[str, Any],
    tracking_uri: str,
    asof: str | None,
    board_banners: list[str],
    live_quote: dict[str, Any] | None = None,
    money_flow_pre: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    live = live_quote if live_quote is not None else _fetch_sina_quote(inst)
    name = live.get("name") or name_hint or inst
    close = live.get("close")
    change = live.get("change")

    score = scores.get(inst)
    missing = score is None
    pct = None if missing else round(_percentile(float(score), all_score_vals), 1)
    bias = _qlib_bias(pct)

    ret5 = ret20 = ma5 = ma20 = vol_ratio = None
    closes = None
    g = snaps.get(inst)
    if g is not None and not g.empty and "$close" in g.columns:
        closes = g["$close"]
        ret5 = _safe_ret(closes, 5)
        ret20 = _safe_ret(closes, 20)
        ma5 = _ma_bias(closes, 5)
        ma20 = _ma_bias(closes, 20)
        if "$volume" in g.columns and len(g["$volume"].dropna()) >= 6:
            vol = g["$volume"].dropna()
            base = float(vol.iloc[-6:-1].mean())
            vol_ratio = float(vol.iloc[-1] / base) if base > 0 else None
        if close is None and len(closes.dropna()):
            close = float(closes.dropna().iloc[-1])
        if change is None and "$change" in g.columns and pd.notna(g["$change"].iloc[-1]):
            change = float(g["$change"].iloc[-1])

    ensemble = {
        "side": "flat",
        "strength": "none",
        "is_strong": False,
        "label": "无K线",
        "votes": [],
        "rsi14": None,
    }
    pos52 = None
    if closes is not None:
        ensemble = evaluate_from_closes(closes)
        pos52 = price_position_52w(closes)

    rs = compute_relative_strength(closes, bench)
    if money_flow_pre is not None:
        mf = money_flow_pre
    elif _is_a_share(inst) or inst.startswith(("SH51", "SH56", "SH58", "SZ15")):
        mf = fetch_money_flow(inst)
    else:
        mf = {
            "status": "missing",
            "label": "非标的跳过资金",
            "bias": "—",
            "latest_main_net": None,
            "five_day_main_net": None,
        }
    calib = calibrate_from_percentile(pct)
    retro = evaluate_score_retrospective(closes)
    health = (
        qlib_top_rule_health(tracking_uri, inst, closes)
        if not missing
        else {"status": "missing", "label": "无模型分，跳过规则健康", "windows": []}
    )

    pack = {
        "qlib_pred": "ok" if not missing else "missing",
        "quote": "ok" if close is not None else "missing",
        "bars": "ok" if closes is not None else "missing",
        "money_flow": mf.get("status") or "missing",
        "relative_strength": "ok" if rs.get("excess_5d") is not None else "missing",
        "retrospective": "ok" if retro.get("status") in {"ok", "decaying"} else "missing",
    }

    quality = 50.0 if pct is None else float(pct)
    horizon = estimate_next_day_up_probability(
        {
            "ret_1d": (change or 0.0) * 100.0,
            "ret_5d": (ret5 or 0.0) * 100.0,
            "rsi14": ensemble.get("rsi14") or 50.0,
            "vol_ratio": vol_ratio or 1.0,
            "ma_bull": bool(
                closes is not None
                and len(closes.dropna()) >= 60
                and float(closes.dropna().iloc[-1])
                > float(closes.dropna().iloc[-20:].mean())
                > float(closes.dropna().iloc[-60:].mean())
            ),
            "above_ma20": bool(ma20 is not None and ma20 >= 0),
            "price_position_52w": pos52,
            "quality_score": quality,
            "qlib_score": score,
        }
    )
    horizon = {
        **horizon,
        "up_probability": calib.get("up_probability", horizon.get("up_probability")),
        "down_probability": calib.get("down_probability", horizon.get("down_probability")),
        "flat_probability": calib.get("flat_probability", horizon.get("flat_probability")),
        "calibration_method": f"{horizon.get('calibration_method')}+{calib.get('calibration_method')}",
        "confidence": calib.get("confidence") or horizon.get("confidence"),
        "note": f"{horizon.get('note')}；{calib.get('note')}",
    }

    constraints = evaluate_constraints(
        name=name, instrument=inst, change=change, vol_ratio=vol_ratio
    )
    if constraints.get("banner") and source == "watchlist":
        board_banners.append(f"{name}: {constraints['banner']}")

    gate = resolve_action(
        qlib_bias=bias,
        ensemble_side=ensemble.get("side") or "flat",
        ensemble_strong=bool(ensemble.get("is_strong")),
        missing_pred=missing,
        limit_like=bool(constraints.get("restricted")),
        name=name,
    )
    board = _board_label(inst)
    if market.get("regime") == "bear" and gate.get("stance") == "BUY" and not ensemble.get("is_strong"):
        gate = {
            **gate,
            "stance": "HOLD",
            "gate": "market_soft",
            "detail": gate.get("detail", "") + "；偏熊市况降级为观望",
        }

    advice = _build_advice(
        name,
        gate["stance"],
        gate,
        horizon,
        pct,
        ma5,
        rs.get("label"),
        mf.get("label"),
        market.get("reason"),
    )
    if is_today_leader:
        advice = f"【今日龙头·第{leader_rank or '?'}名·仅当日】" + advice

    asset_type = board if board != "其他" else ("ETF" if not _is_a_share(inst) else "A股")
    row = {
        "instrument": inst,
        "name": name,
        "tag": tag,
        "source": source,
        "removable": removable,
        "is_today_leader": is_today_leader,
        "leader_rank": leader_rank,
        "asset_type": asset_type,
        "tradeable": bool(_is_main_board(inst) or board == "ETF"),
        "board": board,
        "close": None if close is None else round(float(close), 3),
        "change": None if change is None else round(float(change), 4),
        "model_score": None if score is None else round(float(score), 4),
        "percentile": pct,
        "qlib_bias": bias,
        "qlib_bias_label": _bias_label(bias),
        "stance": gate["stance"],
        "gate": gate.get("gate"),
        "gate_detail": gate.get("detail"),
        "horizon": horizon,
        "ensemble": {
            "side": ensemble.get("side"),
            "strength": ensemble.get("strength"),
            "label": ensemble.get("label"),
            "is_strong": ensemble.get("is_strong"),
        },
        "relative_strength": rs,
        "money_flow": {
            "status": mf.get("status"),
            "bias": mf.get("bias"),
            "latest_main_net": mf.get("latest_main_net"),
            "five_day_main_net": mf.get("five_day_main_net"),
            "label": mf.get("label"),
        },
        "calibration": calib,
        "retrospective": retro,
        "rule_health": health,
        "constraints": constraints,
        "ma5_bias": None if ma5 is None else round(ma5, 4),
        "ma20_bias": None if ma20 is None else round(ma20, 4),
        "ret_5d": None if ret5 is None else round(ret5, 4),
        "ret_20d": None if ret20 is None else round(ret20, 4),
        "vol_ratio": None if vol_ratio is None else round(vol_ratio, 2),
        "pack": pack,
        "advice": advice,
    }
    log_row = None
    if not missing:
        log_row = {
            "asof": asof,
            "instrument": inst,
            "name": name,
            "model_score": row["model_score"],
            "percentile": pct,
            "stance": gate["stance"],
            "direction": horizon.get("direction"),
            "direction_probability": horizon.get("direction_probability"),
            "quality_score": quality,
            "source": source,
        }
    return row, log_row


def _annotate_cached(payload: dict[str, Any], *, stale: bool = False) -> dict[str, Any]:
    out = dict(payload)
    warnings = list(out.get("warnings") or [])
    tag = "stale-cached" if stale else "cached"
    if tag not in warnings:
        warnings.append(tag)
    seen: set[str] = set()
    uniq: list[str] = []
    for w in warnings:
        if w in seen:
            continue
        seen.add(w)
        uniq.append(w)
    out["warnings"] = uniq
    out["cached"] = True
    out["stale"] = stale
    return out


def get_focus_board(
    tracking_uri: str,
    tag: str | None = None,
    log_preds: bool = True,
    refresh: bool = False,
) -> dict[str, Any]:
    cache_key = f"focus:{tracking_uri}:{tag or ''}"
    if not refresh:
        fresh = cache_get(cache_key, allow_stale=False)
        if fresh is not None:
            return _annotate_cached(fresh, stale=False)
        stale = cache_get(cache_key, allow_stale=True)
        if stale is not None:
            if cache_begin_refresh(cache_key):
                def _bg() -> None:
                    try:
                        get_focus_board(
                            tracking_uri, tag=tag, log_preds=log_preds, refresh=True
                        )
                    finally:
                        cache_end_refresh(cache_key)

                threading.Thread(target=_bg, daemon=True, name="focus-swr").start()
            return _annotate_cached(stale, stale=True)

    pruned = prune_non_tradeable()
    watch = [w for w in list_watchlist(tag) if _tradeable_for_user(w.get("instrument") or "")]
    warnings: list[str] = []
    if pruned:
        warnings.append(f"已移除无权买入标的: {', '.join(pruned)}")

    # 与主页完全同一套选股：最多 2 只主板龙头（仅当日展示，永不写入自选）
    leader_board = get_leader_board(tracking_uri, topk=2, refresh=refresh)
    warnings.extend(leader_board.get("warnings") or [])
    leader_cands = [
        c for c in (leader_board.get("candidates") or []) if _tradeable_for_user(c.get("instrument") or "")
    ]
    leader_insts = [c["instrument"] for c in leader_cands]
    leader_set = set(leader_insts)
    leader_rank_map = {c["instrument"]: c.get("rank") for c in leader_cands}
    leader_name_map = {c["instrument"]: c.get("name") for c in leader_cands}

    pred = load_latest_day_scores(tracking_uri)
    warnings.extend(pred.get("warnings") or [])
    scores: dict[str, float] = pred.get("scores") or {}
    asof = leader_board.get("asof") or pred.get("asof")
    run_id = leader_board.get("run_id") or pred.get("run_id")
    all_score_vals = list(scores.values())
    market = leader_board.get("market_state") or get_market_state(asof)
    bench = load_benchmark_closes(asof) if asof else None

    watch_insts = [w["instrument"] for w in watch]
    # 每日必分析：固定自选 ∪ 当日龙头（龙头不入库）
    union: list[str] = []
    for i in watch_insts + leader_insts:
        if i not in union:
            union.append(i)

    snaps: dict[str, pd.DataFrame] = {}
    if asof and union:
        need = [i for i in union if _is_a_share(i) or _is_main_board(i)]
        try:
            snaps = _load_focus_snapshot(asof, need) if need else {}
        except Exception as e:
            warnings.append(f"snapshot failed: {e}")

    live_quotes = _fetch_sina_quotes_many(union) if union else {}
    money_flows: dict[str, dict[str, Any]] = {}
    if union:
        missing_mf = {
            "status": "missing",
            "label": "资金流暂不可用（超时跳过）",
            "bias": "—",
            "latest_main_net": None,
            "five_day_main_net": None,
        }
        with ThreadPoolExecutor(max_workers=min(8, len(union))) as pool:
            futs = {pool.submit(fetch_money_flow, inst): inst for inst in union}
            done, pending = wait(futs, timeout=3.0)
            for fut in done:
                inst = futs[fut]
                try:
                    money_flows[inst] = fut.result()
                except Exception as e:
                    money_flows[inst] = {
                        **missing_mf,
                        "label": f"资金流失败:{e}",
                    }
            for fut in pending:
                inst = futs[fut]
                money_flows[inst] = dict(missing_mf)
                fut.cancel()

    analyzed: dict[str, dict[str, Any]] = {}
    log_rows: list[dict[str, Any]] = []
    board_banners: list[str] = []

    # 先每日必分析固定自选
    for w in watch:
        inst = w["instrument"]
        row, log_row = _analyze_one(
            inst=inst,
            name_hint=w.get("name") or inst,
            tag=w.get("tag") or "特别关注",
            source="watchlist",
            removable=True,
            is_today_leader=inst in leader_set,
            leader_rank=leader_rank_map.get(inst) if inst in leader_set else None,
            scores=scores,
            all_score_vals=all_score_vals,
            snaps=snaps,
            bench=bench,
            market=market,
            tracking_uri=tracking_uri,
            asof=asof,
            board_banners=board_banners,
            live_quote=live_quotes.get(inst),
            money_flow_pre=money_flows.get(inst),
        )
        analyzed[f"watch:{inst}"] = row
        analyzed[inst] = row
        if log_row:
            log_rows.append(log_row)

    # 再分析当日龙头（不在自选里的才新建；在自选里的复用结论并标当日龙头）
    for inst in leader_insts:
        if f"watch:{inst}" in analyzed:
            row = dict(analyzed[f"watch:{inst}"])
            row["source"] = "leader"
            row["removable"] = False
            row["tag"] = "今日龙头"
            row["is_today_leader"] = True
            row["leader_rank"] = leader_rank_map.get(inst)
            for c in leader_cands:
                if c["instrument"] == inst:
                    row["composite_score"] = c.get("composite_score")
                    row["leader_home_advice"] = c.get("advice")
                    if c.get("advice"):
                        row["advice"] = f"{row['advice']}｜主页口径：{c['advice']}"
                    break
            analyzed[f"leader:{inst}"] = row
            continue
        row, log_row = _analyze_one(
            inst=inst,
            name_hint=leader_name_map.get(inst) or inst,
            tag="今日龙头",
            source="leader",
            removable=False,
            is_today_leader=True,
            leader_rank=leader_rank_map.get(inst),
            scores=scores,
            all_score_vals=all_score_vals,
            snaps=snaps,
            bench=bench,
            market=market,
            tracking_uri=tracking_uri,
            asof=asof,
            board_banners=board_banners,
            live_quote=live_quotes.get(inst),
            money_flow_pre=money_flows.get(inst),
        )
        for c in leader_cands:
            if c["instrument"] == inst:
                row["composite_score"] = c.get("composite_score")
                row["leader_home_advice"] = c.get("advice")
                if c.get("advice"):
                    row["advice"] = f"{row['advice']}｜主页口径：{c['advice']}"
                break
        analyzed[f"leader:{inst}"] = row
        if log_row:
            log_rows.append(log_row)

    leaders = [analyzed[f"leader:{i}"] for i in leader_insts if f"leader:{i}" in analyzed]
    watch_items = [
        analyzed[f"watch:{w['instrument']}"]
        for w in watch
        if f"watch:{w['instrument']}" in analyzed
    ]

    if log_preds and log_rows:
        try:
            append_predictions(log_rows)
        except Exception as e:
            warnings.append(f"tracker log failed: {e}")

    learn = {"logged": 0, "filled": 0, "note": ""}
    try:
        bf = backfill_prediction_outcomes()
        learn = learning_stats()
        # keep learning in payload; don't spam yellow warning list
        if bf.get("error"):
            warnings.append(f"自学习回填失败: {bf['error']}")
    except Exception as e:
        warnings.append(f"self-learn failed: {e}")

    # drop noisy artifact dumps / internal source tags from UI
    clean_warnings: list[str] = []
    skip_prefixes = (
        "Could not find port_analysis",
        "Could not find report_normal",
        "No summary metrics",
        "  - ",
        "source=",
        "cached",
    )
    for w in warnings:
        if any(str(w).startswith(p) or p in str(w) for p in skip_prefixes):
            continue
        clean_warnings.append(w)
    warnings = clean_warnings

    all_for_summary = leaders + watch_items
    # 去重统计：同一票在龙头+自选只计一次
    seen = set()
    uniq = []
    for x in all_for_summary:
        if x["instrument"] in seen:
            continue
        seen.add(x["instrument"])
        uniq.append(x)

    summary = {
        "total": len(uniq),
        "with_pred": sum(1 for x in uniq if x.get("model_score") is not None),
        "buy": sum(1 for x in uniq if x.get("stance") == "BUY"),
        "sell": sum(1 for x in uniq if x.get("stance") == "SELL"),
        "hold": sum(1 for x in uniq if x.get("stance") == "HOLD"),
        "pool_size": len(scores),
        "leader_count": len(leaders),
        "watchlist_count": len(watch_items),
    }

    permission_note = "账户权限：仅主板可买；创业板/科创板/北交所不展示"
    align_note = (
        f"今日龙头 {len(leaders)} 只仅当天展示、不写入自选；"
        f"自选 {len(watch_items)} 只每日必分析"
    )
    constraint_banner = leader_board.get("constraint_banner") or permission_note
    constraint_banner = f"{constraint_banner}；{align_note}"
    if board_banners:
        constraint_banner = f"{constraint_banner}；" + " ｜ ".join(board_banners[:3])

    result = {
        "asof": asof,
        "run_id": run_id,
        "universe": "当日主板龙头（临时）+ 主板自选（每日分析）",
        "note": (
            "自选只保留可买主板，每天都会完整分析；"
            "系统选出的最多 2 只龙头只在当天展示，不会加入或常驻自选。"
        ),
        "market_state": market,
        "constraint_banner": constraint_banner,
        "leaders": leaders,
        "watchlist_items": watch_items,
        "items": watch_items,  # 兼容旧前端
        "summary": summary,
        "learning": learn,
        "warnings": warnings,
        "cached": False,
    }
    cache_set(cache_key, result)
    return result
