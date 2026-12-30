"""特别关注：当日龙头（临时）+ 固定自选每日分析；权限外不展示。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from concurrent.futures import ThreadPoolExecutor, wait

from app.services.board_cache import cache_get, cache_meta, cache_set, fingerprint, refresh_in_background, release_key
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
    learning_stats,
)
from app.services.probability_calibrate import (
    ENGINE_1D,
    ENGINE_5D,
    admit_samples,
    calibrate_from_percentile,
    load_history,
    market_sessions,
    probability_event,
    provider_days,
    ret5_evidence,
    session_after,
    training_cutoff,
)
from app.services.relative_strength import compute_relative_strength, load_benchmark_closes
from app.services.retrospective import evaluate_score_retrospective
from app.services.rule_health import qlib_top_rule_health
from app.services.short_horizon import estimate_next_day_up_probability
from app.services.signal_gate import diagnosis_label, intent, intent_from_plan, resolve_action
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
    parts = [f"【{name}】{stance}（{gate.get('detail')}）"]
    if mkt_label:
        parts.append(mkt_label)
    if pct is not None:
        parts.append(f"Qlib 全截面分位 {pct:.0f}%")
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
    from app.core.config import qlib_data_path

    qlib.init(provider_uri=qlib_data_path(), region=REG_CN)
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


def _asof_return(closes: pd.Series | None, asof: str | None) -> float | None:
    """Close-to-close return of ``asof`` itself; ``None`` when that bar is missing."""
    if closes is None or not asof:
        return None
    s = closes.dropna()
    if len(s) < 2 or str(pd.Timestamp(s.index[-1]).date()) != str(asof)[:10]:
        return None
    return _safe_ret(s, 1)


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
    evidence: dict[str, Any] | None = None,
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
    # Events are anchored at the asof close, whatever the later live quote says.
    day_ret = _asof_return(closes, asof)
    heur = estimate_next_day_up_probability(
        {
            "ret_1d": (day_ret or 0.0) * 100.0,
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
    ev_ctx = evidence or {}
    hist, cal = ev_ctx.get("history"), ev_ctx.get("calendar")
    gen = ev_ctx.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bundle, adm = ev_ctx.get("model_bundle"), ev_ctx.get("admitted") or {}
    horizon = probability_event("up_1d", heur["p_up_raw"] if day_ret is not None else None, asof=asof,
                                engine_version=ENGINE_1D, history=hist, calendar=cal, generated_at=gen,
                                data_quality="ok" if pct is not None else "no_model_score",
                                model_version=bundle, admitted=adm.get("up_1d"))
    calib = calibrate_from_percentile(pct, asof=asof, history=hist, calendar=cal, generated_at=gen,
                                      model_version=bundle, admitted=adm.get("up_5d"))
    rank_ev = ret5_evidence(pct, asof=asof, model_version=ev_ctx.get("model_version"), generated_at=gen)
    events = {"up_1d": horizon, "up_5d": calib, "ret5_rank": rank_ev}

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
        diagnosis_label(gate),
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
        "diagnosis": diagnosis_label(gate),
        "gate": gate.get("gate"),
        "gate_detail": gate.get("detail"),
        "horizon": horizon,
        "price_source": "sina_quote" if live.get("close") is not None else ("qlib_adjusted_close" if close is not None else None),
        "price_time": live.get("quote_time") if live.get("close") is not None else (
            str(pd.Timestamp(closes.dropna().index[-1]).date()) if close is not None else None),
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
        "events": events,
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
            "release_id": ev_ctx.get("release_id"),
            "model_version": ev_ctx.get("model_version"),
            "model_bundle": bundle,
            "scores_release_id": ev_ctx.get("scores_release_id"),
            "data_version": ev_ctx.get("data_version"),
            "input_scope": {"pool_size": len(all_score_vals), "bars_through": asof},
            "generated_at": gen,
            "events": {k: {f: e.get(f) for f in ("event_id", "raw_p_up", "calibrated_p_up", "p_up", "engine_version",
                                                 "calibration_version", "outcome_field", "data_quality",
                                                 "target_session", "training_cutoff", "admitted_samples")}
                       for k, e in events.items() if k != "ret5_rank"},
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
    refresh: bool = False,
    db: Any = None,
) -> dict[str, Any]:
    """Read-only view; recording predictions is ``record_focus_predictions``.

    Account actions appear only when ``db`` holds an initialized account.
    """
    board, _ = _focus_board(tracking_uri, tag=tag, refresh=refresh)
    return with_account_intent(board, db)


def _strategy_snapshot(pred: dict[str, Any]) -> dict[str, Any]:
    """The desk's ranking of the same release the diagnosis reads."""
    from app.services import rebalance_service as rs

    release_id = pred.get("release_id")
    if not any(str(w) == "source=production_signal" for w in pred.get("warnings") or []) and not release_id:
        return {"state": "unavailable", "release_id": release_id, "asof": None, "size": 0, "ranks": {}}
    try:
        rid, asof, rows = rs.load_signal_snapshot(release_id)
    except Exception:
        rid, asof, rows = release_id, None, []
    state = "ok" if rows and rid == release_id else "unavailable"
    ranks = {r["instrument"]: r for r in rows} if state == "ok" else {}
    pool = rs.pool_label()
    return {"state": state, "release_id": rid, "asof": asof, "size": len(ranks), "ranks": ranks, "pool": pool,
            "provenance": provenance(pred)}


def provenance(pred: dict[str, Any]) -> dict[str, Any]:
    status = pred.get("scores_status") or ("unknown" if pred.get("release_id") else "legacy_unverified")
    return {"scores_release_id": pred.get("scores_release_id"), "scores_status": status,
            "reference_only": status != "official", "published_at": pred.get("published_at"),
            "effective_from": pred.get("effective_from"), "data_version": pred.get("data_version"),
            "data_quality": pred.get("data_quality"), "model_version": pred.get("model_version")}


def _attach_strategy(row: dict[str, Any], snap: dict[str, Any]) -> None:
    r = snap["ranks"].get(row["instrument"])
    if snap["state"] != "ok":
        status = "unknown"
    elif r:
        status = "ranked"
    else:
        status = "out_of_pool" if row.get("model_score") is not None else "no_signal"
    row["strategy"] = {"status": status, "pool": snap.get("pool") or "执行台主板候选池", "release_id": snap["release_id"],
                       "asof": snap["asof"], "rank": r["rank"] if r else None,
                       "percentile": r["percentile"] if r else None, "size": snap["size"],
                       **(snap.get("provenance") or {})}


def _rows(board: dict[str, Any]) -> list[dict[str, Any]]:
    return [*board.get("leaders", []), *board.get("watchlist_items", [])]


def with_account_intent(board: dict[str, Any], db: Any = None) -> dict[str, Any]:
    """Overlay the desk plan on a copy of the diagnostic board."""
    out = {**board, "leaders": [dict(x) for x in board.get("leaders") or []],
           "watchlist_items": [dict(x) for x in board.get("watchlist_items") or []]}
    out["items"] = out["watchlist_items"]
    release_id = board.get("release_id")
    context: dict[str, Any] = {"state": "no_context", "release_id": release_id}
    plan: dict[str, Any] | None = None
    blocker = intent("no_context", "尚未初始化执行台账户，只展示排名与诊断证据")
    if db is not None:
        try:
            from app.services import rebalance_service as rs

            if rs.get_config(db) is not None:
                desk = rs.cached_dashboard(db)
                candidate = desk.get("plan") or {}
                context.update(release_id=desk.get("release_id"), checked_at=candidate.get("checked_at"),
                               signal_asof=candidate.get("signal_asof"), schedule=candidate.get("schedule"),
                               cache=desk.get("cache"), account_version=desk.get("account_version"),
                               **{k: (candidate.get("binding") or {}).get(k)
                                  for k in ("plan_id", "review_deadline", "blocked")},
                               scores_release_id=(candidate.get("provenance") or {}).get("scores_release_id"))
                mine = (board.get("provenance") or {}).get("scores_release_id")
                same = desk.get("release_id") == release_id and candidate.get("signal_asof") == board.get("asof") \
                    and (mine is None or mine == context["scores_release_id"])
                if candidate.get("signal_asof") and same:
                    plan, context["state"] = candidate, "ok"
                else:
                    context["state"] = "unavailable"
                    blocker = intent("unavailable", "执行台计划与诊断使用的信号版本不一致"
                                     if candidate.get("signal_asof") else "执行台没有可用信号")
        except Exception as e:
            context["state"] = "unavailable"
            blocker = intent("unavailable", f"执行台计划暂不可用：{type(e).__name__}")
    for row in _rows(out):
        strategy = (row.get("strategy") or {}).get("status")
        row["account_intent"] = (intent_from_plan(row["instrument"], plan, in_pool=strategy == "ranked",
                                                  has_score=row.get("model_score") is not None)
                                 if plan is not None else dict(blocker))
    out["account_context"] = context
    return out


def _refresh_quotes(board: dict[str, Any]) -> dict[str, Any]:
    rows = _rows(board)
    insts = list(dict.fromkeys(r["instrument"] for r in rows))
    try:
        quotes = _fetch_sina_quotes_many(insts) if insts else {}
    except Exception:
        return board

    def fresh(r: dict[str, Any]) -> dict[str, Any]:
        q = quotes.get(r["instrument"]) or {}
        if q.get("close") is None or q.get("quote_time") in (None, r.get("price_time")):
            return r
        return {**r, "close": round(float(q["close"]), 3),
                "change": round(float(q.get("change") or 0.0), 4), "price_source": "sina_quote",
                "price_time": q["quote_time"]}

    watch = [fresh(r) for r in board.get("watchlist_items") or []]
    return {**board, "leaders": [fresh(r) for r in board.get("leaders") or []], "watchlist_items": watch,
            "items": watch}


def focus_key(tracking_uri: str, tag: str | None, watch: list[dict[str, Any]] | None = None,
              release: str | None = None) -> str:
    """Keyed by signal release and the exact watchlist membership."""
    if watch is None:
        watch = [w for w in list_watchlist(tag) if _tradeable_for_user(w.get("instrument") or "")]
    members = fingerprint([(w.get("instrument"), w.get("name"), w.get("tag")) for w in watch])
    return f"focus:v3:{tracking_uri}:{tag or ''}:{release or release_key()}:{members}"


def _focus_board(
    tracking_uri: str,
    tag: str | None = None,
    refresh: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    watch = [w for w in list_watchlist(tag) if _tradeable_for_user(w.get("instrument") or "")]
    release = release_key()
    cache_key = focus_key(tracking_uri, tag, watch, release)
    if not refresh:
        hit = cache_get(cache_key, allow_stale=False)
        stale = hit is None
        if stale:
            hit = cache_get(cache_key, allow_stale=True)
            if hit is not None:
                refresh_in_background(cache_key, lambda: _focus_board(tracking_uri, tag=tag, refresh=True),
                                      "focus-swr")
        if hit is not None:
            out = _refresh_quotes(_annotate_cached(hit, stale=stale))
            out["cache"] = cache_meta(cache_key, hit=True, stale=stale)
            return out, []

    warnings: list[str] = []

    # 与主页完全同一套选股：最多 2 只主板龙头（仅当日展示，永不写入自选）
    leader_board = get_leader_board(tracking_uri, topk=2, refresh=refresh)
    if leader_board.get("stale"):
        leader_board = get_leader_board(tracking_uri, topk=2, refresh=True)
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
    asof = pred.get("asof") or leader_board.get("asof")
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

    history, sessions = load_history(), market_sessions() or provider_days()
    gen = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bundle = pred.get("model_bundle") or pred.get("model_version")
    cutoff = training_cutoff(asof, gen, sessions)
    evidence = {"history": history, "calendar": sessions, "generated_at": gen,
                "release_id": pred.get("release_id"), "model_version": pred.get("model_version"),
                "model_bundle": bundle, "scores_release_id": pred.get("scores_release_id"),
                "data_version": pred.get("data_version"),
                "admitted": {e: admit_samples(e, history, asof=asof, cutoff=cutoff, engine_version=v,
                                              model_version=bundle, calendar=sessions)
                             for e, v in (("up_1d", ENGINE_1D), ("up_5d", ENGINE_5D))}}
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
            evidence=evidence,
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
            evidence=evidence,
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

    snapshot = _strategy_snapshot(pred)
    for row in leaders + watch_items:
        _attach_strategy(row, snapshot)

    learn = {"logged": 0, "filled": 0, "note": ""}
    try:
        learn = learning_stats()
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
        "release_id": pred.get("release_id"),
        "provenance": provenance(pred),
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
    rid = pred.get("release_id")
    if release == release_key() and (rid is None or rid == release):
        cache_set(cache_key, result)
    return {**result, "stale": False, "cache": cache_meta(cache_key, hit=False)}, log_rows


def _now() -> datetime:
    return datetime.now()


def record_focus_predictions(tracking_uri: str, *, job: str, now: datetime | None = None,
                             clock: Any = None) -> dict[str, Any]:
    """Record the focus events of one session; the first record of each identity is kept.

    The window runs from this batch's availability to the next open and is
    rechecked at commit. Anything committed outside it is kept only as diagnostics.
    """
    from app.services.prediction_tracker import DIAGNOSTIC, FORMAL

    if not str(job or "").strip():
        raise ValueError("job identity required")
    tick = clock or ((lambda: now) if now is not None else _now)
    fmt = lambda t: t.strftime("%Y-%m-%d %H:%M:%S")  # noqa: E731
    started = fmt(tick())
    removed = prune_non_tradeable()
    board, rows = _focus_board(tracking_uri, refresh=True)
    generated = fmt(tick())
    asof = board.get("asof")
    out = {"ok": False, "job": job, "asof": asof, "release_id": board.get("release_id"),
           "candidates": len(rows), "added": 0, "pruned_watchlist": removed,
           "started_at": started, "generated_at": generated}
    if not asof:
        return {**out, "reason": "no_signal"}
    day = str(asof)[:10]
    prov = board.get("provenance") or {}
    sessions = market_sessions()
    nxt = session_after(sessions, day)
    start = max(f"{day} 15:00:00", str(prov.get("published_at") or ""))
    opens = f"{nxt} 09:30:00" if nxt else None
    verdict: dict[str, Any] = {}

    def stamp(r: dict[str, Any]) -> dict[str, Any]:
        if not verdict:
            committed = fmt(tick())
            why = ("calendar_unknown" if opens is None else
                   f"outside_recording_window:{start}..{opens}" if not (start <= started <= generated <= committed < opens)
                   else f"unofficial_scores:{prov.get('scores_status')}" if prov.get("reference_only", True)
                   else "model_version_unknown" if not r.get("model_bundle") else None)
            verdict.update(committed_at=committed, reason=why)
        evs = {}
        for k, e in (r.get("events") or {}).items():
            h = 1 if k == "up_1d" else 5
            evs[k] = {**e, "target_session": session_after(sessions, day, h)}
        return {**r, "events": evs, "started_at": started, "generated_at": generated,
                "committed_at": verdict["committed_at"], "window_start": start, "deadline": opens,
                "record_kind": DIAGNOSTIC if verdict["reason"] else FORMAL, "diagnostic_reason": verdict["reason"]}

    added = append_predictions([{**r, "recorded_by": job} for r in rows], stamp=stamp)
    if not verdict:
        stamp({"events": {}, "model_bundle": "none"})
    out.update(committed_at=verdict["committed_at"], window=[start, opens])
    if verdict["reason"]:
        return {**out, "skipped": True, "reason": verdict["reason"], "diagnostic_added": added}
    out["added"] = added
    out["ok"] = True
    return out


def record_daily_focus(*, job: str = "daily_pipeline") -> dict[str, Any]:
    import os

    from app.core.config import DEFAULT_MLFLOW_DIR

    uri = os.environ.get("MLFLOW_TRACKING_URI") or f"file:{DEFAULT_MLFLOW_DIR}"
    return record_focus_predictions(uri, job=job)
