from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.services.production import backtest_contract as bc
from app.services.production import portfolio_run as pr
from app.services.production import weekly_replay as wr

pytestmark = pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")

CAL = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-01-02", "2023-08-31")]
CODES = [f"SH60{i:04d}" for i in range(12)]
START = 100
SUSPENDED = CODES[0]
SUSP = (START + 20, START + 21)
INDUSTRY = {c: {"l1": f"L{i % 6}", "l2": f"I{i % 6}"} for i, c in enumerate(CODES)}
PARAMS = {"topk": 4, "n_drop": 1, "max_per_l2": 2, "rebalance_weekday": 4, "use_inverse_vol": True}


def _prices():
    rng = np.random.default_rng(3)
    close = pd.DataFrame({c: 10 * np.exp(np.cumsum(rng.normal(0, 0.01, len(CAL)))) for c in CODES}, index=CAL)
    open_ = close.shift(1).fillna(close) * 1.001
    return close, open_


def _suspend(close, open_):
    for i in SUSP:
        close.at[CAL[i], SUSPENDED] = np.nan
        open_.at[CAL[i], SUSPENDED] = np.nan
    return close, open_


def _write_provider(root: Path, *, factor_gap: bool = False) -> Path:
    close, open_ = _suspend(*_prices())
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("\n".join(CAL) + "\n")
    (root / "calendars" / "day_future.txt").write_text("\n".join(CAL + ["2023-09-01"]) + "\n")
    (root / "instruments").mkdir()
    (root / "instruments" / "all.txt").write_text("".join(f"{c}\t{CAL[0]}\t{CAL[-1]}\n" for c in CODES))
    (root / "instruments" / "csi300.txt").write_text("".join(f"{c}\t{CAL[0]}\t{CAL[-1]}\n" for c in CODES))
    for c in CODES + ["SH000300"]:
        cl = close[c] if c in close else pd.Series(3000 + np.arange(len(CAL)) * 1.0, index=CAL)
        op = open_[c] if c in open_ else cl
        n = len(CAL)
        factor = np.ones(n)
        if factor_gap and c == CODES[1]:
            factor[-3] = np.nan
        series = {"close": cl.to_numpy(), "open": op.to_numpy(), "volume": np.where(cl.isna(), np.nan, 1e6),
                  "change": cl.ffill().pct_change().fillna(0).to_numpy(), "factor": factor}
        d = root / "features" / c.lower()
        d.mkdir(parents=True)
        for f, v in series.items():
            np.concatenate([[0.0], v]).astype("<f4").tofile(d / f"{f}.day.bin")
    return root


def _signal(days=CAL[START:], flip_at: str | None = None) -> pd.DataFrame:
    rows = {}
    for d in days:
        for i, c in enumerate(CODES):
            s = 1.0 - i / 100
            if flip_at and d >= flip_at and c == SUSPENDED:
                s = -5.0
            rows[(pd.Timestamp(d), c)] = s
    idx = pd.MultiIndex.from_tuples(rows, names=["datetime", "instrument"])
    return pd.DataFrame({"score": list(rows.values())}, index=idx)


def _cfg(root: Path, provider: Path, pred: pd.DataFrame, **caps) -> dict:
    sd = root / "signals"
    sd.mkdir(parents=True, exist_ok=True)
    pred.to_pickle(sd / "pred_latest.pkl")
    port = {"topk_dropout": 4, "n_drop": 1, "soft_topk": 4, "trade_impact_limit": 1.0, "backtest_days": 60,
            "risk_lookback": 30, "risk_prepare_days": 10, "account": 10_000_000,
            "riskdata_root": str(root / "risk"), **caps}
    return {"paths": {"provider_uri": str(provider), "signal_dir": str(sd), "state_dir": str(root / "state"),
                      "report_dir": str(root / "reports")},
            "market": {"instruments": "csi300", "benchmark": "SH000300"}, "capabilities": {"portfolio": port}}


@pytest.fixture(scope="module")
def provider(tmp_path_factory):
    return _write_provider(tmp_path_factory.mktemp("pit") / "cn")


@pytest.fixture()
def quiet(monkeypatch):
    monkeypatch.setenv("STUDIO_QLIB_KERNELS", "1")
    orig = pr.latest_holdings
    monkeypatch.setattr(pr, "latest_holdings", lambda p, c: orig(p, c, resolve_names=False))


def _positions(res):
    return pickle.loads((Path(res["report_dir"]) / "positions.pkl").read_bytes())


def _report(res):
    return pd.read_pickle(Path(res["report_dir"]) / "report_normal.pkl")


def test_later_suspension_does_not_remove_earlier_rows(tmp_path, provider, quiet):
    res = pr.run_topk_dropout(_cfg(tmp_path, provider, _signal()))
    assert res["ok"], res
    assert res["signal"]["kind"] == "research_replay"
    assert res["signal_coverage"]["rows_unpriced_on_signal_date"] == len(SUSP)
    pos = _positions(res)
    assert SUSPENDED in pos[pd.Timestamp(CAL[START + 1])].get_stock_list()
    before = pos[pd.Timestamp(CAL[SUSP[0] - 1])]
    during = pos[pd.Timestamp(CAL[SUSP[0]])]
    assert during.get_stock_amount(SUSPENDED) == before.get_stock_amount(SUSPENDED)
    assert during.get_stock_price(SUSPENDED) == before.get_stock_price(SUSPENDED)
    assert res["valuation"]["stale_holding_days"] == len(SUSP)
    assert res["valuation"]["status"] == "complete"
    assert res["execution"]["lot_rounding"] is True
    amt = during.get_stock_amount(SUSPENDED)
    assert abs(amt / 100 - round(amt / 100)) < 1e-6


def test_soft_topk_survives_suspension_and_exit(tmp_path, provider, quiet):
    sig = _signal(flip_at=CAL[SUSP[0] - 1])
    res = pr.run_soft_topk(_cfg(tmp_path, provider, sig))
    assert res["ok"], res
    pos = _positions(res)
    assert np.isfinite(_report(res)["account"]).all()
    held = pos[pd.Timestamp(CAL[SUSP[0] - 1])].get_stock_amount(SUSPENDED)
    for i in SUSP:
        assert pos[pd.Timestamp(CAL[i])].get_stock_amount(SUSPENDED) == held
    assert SUSPENDED not in pos[pd.Timestamp(CAL[SUSP[-1] + 1])].get_stock_list()


def test_cost_is_deducted_once(tmp_path, provider, quiet):
    rep = _report(pr.run_topk_dropout(_cfg(tmp_path, provider, _signal())))
    s = bc.excess_series(rep)
    assert (s["cost"] > 0).any()
    np.testing.assert_allclose(s["net"], rep["return"] - rep["cost"] - rep["bench"])
    np.testing.assert_allclose((rep["return"] - rep["cost"]).iloc[1:].to_numpy(),
                               rep["account"].pct_change().iloc[1:].to_numpy(), atol=1e-10)


def test_missing_factor_and_thin_cash_are_disclosed(tmp_path, quiet):
    prov = _write_provider(tmp_path / "cn", factor_gap=True)
    res = pr.run_topk_dropout(_cfg(tmp_path, prov, _signal(CAL[-30:]), account=2_000))
    assert res["ok"], res
    assert res["execution"]["lot_rounding"] is False
    rep = _report(res)
    assert (rep["cash"] >= -1e-6).all()


def test_window_does_not_run_past_executable_calendar(tmp_path, provider, quiet):
    raw = _write_provider(tmp_path / "cn")
    (raw / "calendars" / "day_future.txt").unlink()
    cfg = _cfg(tmp_path, raw, _signal(CAL[-10:]))
    pr.ensure_qlib(cfg)
    win = bc.exec_window(cfg, _signal(CAL[-10:]), days=0)
    assert win["end"] == CAL[-2] and win["end_clamped"]
    with pytest.raises(bc.BacktestBlocked, match="signal_after_calendar_end"):
        bc.exec_window(cfg, _signal(CAL[-3:] + ["2023-09-04"]), days=0)


def test_unresolved_holding_is_reported(tmp_path):
    class P:
        position = {"SH600000": {"weight": 0.5}}

        def get_stock_list(self):
            return ["SH600000"]

        def get_stock_price(self, c):
            return 1.0

    days = pd.bdate_range("2023-01-02", periods=bc.STALE_UNRESOLVED_SESSIONS)
    rep = pd.DataFrame({"account": 1.0, "return": 0.0, "cost": 0.0, "cash": 0.0}, index=days)
    close = pd.Series(np.nan, index=pd.MultiIndex.from_product([days, ["SH600000"]]))
    assert bc.valuation_audit(rep, {d: P() for d in days}, close)["status"] == "incomplete"
    rep.loc[days[0], "account"] = np.nan
    with pytest.raises(bc.BacktestBlocked, match="nonfinite_account"):
        bc.valuation_audit(rep, {}, close)


def test_enhanced_indexing_requires_every_risk_day(tmp_path, provider, quiet):
    cfg = _cfg(tmp_path, provider, _signal(), backtest_days=15)
    prepared = pr.prepare_riskdata(cfg)
    assert prepared["coverage_days"] == 16
    root = Path(prepared["riskdata_root"])
    win = bc.exec_window(cfg, _signal(), days=15)
    info, uni = bc.check_risk_coverage(root, win)
    assert info["covered"] == 15 and info["last_required"] == CAL[-2] and uni == set(CODES)

    gap = root / pd.Timestamp(CAL[-5]).strftime("%Y%m%d") / "factor_exp.pkl"
    frame = pd.read_pickle(gap)
    frame.drop(frame.index[0]).to_pickle(gap)
    (Path(cfg["paths"]["report_dir"]) / "portfolio_enhanced_indexing").mkdir(parents=True)
    stale = Path(cfg["paths"]["report_dir"]) / "portfolio_enhanced_indexing" / "report_normal.pkl"
    stale.write_bytes(b"old")
    res = pr.run_enhanced_indexing(cfg)
    assert not res["ok"] and res["status"] == "blocked"
    assert res["blocked_reason"] == "risk_data_incomplete"
    assert res["blocked_detail"]["missing"] == {CAL[-5]: "specific_risk_index_mismatch"}
    assert res["requested_window"] == win["requested"]
    assert not stale.exists()


def test_enhanced_indexing_excludes_names_outside_universe(tmp_path, provider, quiet):
    cfg = _cfg(tmp_path, provider, _signal(), backtest_days=5)
    root = pr.prepare_riskdata(cfg)["riskdata_root"]
    strat = bc.CausalEnhancedIndexing(universe_cfg={"market": {"exclude_prefixes": ["6000"]}},
                                      signal=_signal()["score"], riskmodel_root=root, market="csi300")
    assert strat.get_risk_data(pd.Timestamp(CAL[-2]))[4] == set(CODES)
    with pytest.raises(bc.BacktestBlocked):
        strat.get_risk_data(pd.Timestamp(CAL[0]))


def test_enhanced_indexing_runs_on_complete_risk_data(tmp_path, provider, quiet):
    cfg = _cfg(tmp_path, provider, _signal(), backtest_days=len(CAL) - SUSP[0] + 3,
               enhanced_indexing_optimizer={"b_dev": 0.2, "delta": 1.0})
    res = pr.run_enhanced_indexing(cfg)
    assert res["ok"], res
    assert res["risk_coverage"]["covered"] == res["risk_coverage"]["required"]
    assert res["benchmark_weights"].startswith("missing")


def _market():
    c, o = _prices()
    return wr.Market(c, o, pd.DataFrame(1.0, index=CAL, columns=CODES),
                     pd.Series(3000 + np.arange(len(CAL), dtype=float), index=CAL))


FRIDAYS = [d for d in CAL[START + 1:] if pd.Timestamp(d).weekday() == 4]


def _replay(m, sig=None, **kw):
    sig = bc.BacktestSignal(sig if sig is not None else _signal(), None)
    kw.setdefault("exposure_path", 0.95)
    return wr.replay(sig, m, industry=INDUSTRY, params=PARAMS, cash=300_000.0, **kw)


def _intent(entry):
    return [(o["instrument"], o["side"], o["planned_shares"], o["plan_price"]) for o in entry["orders"]]


def test_friday_close_cannot_change_1445_plan():
    f = FRIDAYS[1]
    base = _replay(_market())["ledger"][1]
    c, o = _prices()
    c.loc[c.index >= f] *= 1.05
    m2 = wr.Market(c, o, pd.DataFrame(1.0, index=CAL, columns=CODES), _market().bench)
    other = _replay(m2, _signal(flip_at=f))["ledger"][1]
    assert base["date"] == f and base["signal_asof"] < f
    assert _intent(other) == _intent(base)
    assert other["top_ranked"] == base["top_ranked"]


def test_late_publication_is_not_used():
    f = FRIDAYS[1]
    prev = CAL[CAL.index(f) - 1]
    sig = bc.BacktestSignal(_signal(), "r", {prev: f"{f} 16:00:00"})
    dates = CAL[START:]
    assert wr.signal_date_at(sig, dates, f) == CAL[CAL.index(f) - 2]
    sig.published_at[prev] = f"{f} 06:40:00"
    assert wr.signal_date_at(sig, dates, f) == prev


def test_review_cancels_and_rolls_account():
    c, o = _prices()
    f0, f1 = FRIDAYS[0], FRIDAYS[1]
    k = CAL.index(f1)
    # SUSPENDED is held and gets a limit-down close on f1 while its signal collapsed on f1-1.
    c.loc[c.index >= f1, SUSPENDED] *= 0.8
    m = wr.Market(c, o, pd.DataFrame(1.0, index=CAL, columns=CODES), _market().bench)
    res = _replay(m, _signal(flip_at=CAL[k - 1]))
    first, second = res["ledger"][0], res["ledger"][1]
    assert first["date"] == f0 and SUSPENDED in first["holdings"]
    sell = next(o for o in second["orders"] if o["instrument"] == SUSPENDED)
    assert sell["side"] == "SELL" and sell["review"] == "cancelled" and sell["review_reason"] == "limit_down"
    assert sell["filled_shares"] == 0 and second["holdings"][SUSPENDED] == first["holdings"][SUSPENDED]
    assert all(o["filled_shares"] % 100 == 0 for e in res["ledger"] for o in e["orders"] if o["side"] == "BUY")
    assert min(e["cash"] for e in res["ledger"]) >= 0
    total = sum(res["pnl_contribution"]["by_l2"].values())
    assert total == pytest.approx(res["final_equity"] - 300_000, abs=0.1)


def test_full_and_partial_books_take_different_exit_paths():
    m = _market()
    f = FRIDAYS[1]
    asof = CAL[CAL.index(f) - 1]
    s = pd.Series({c: 1 - i / 100 for i, c in enumerate(CODES)})
    quotes = wr.proxy_quotes(m, f, CODES, field_name="open")

    def plan(held):
        acct = wr.Account(50_000.0, {c: wr.Holding(1000, 1.0, 10.0, CAL[START]) for c in held})
        return wr.plan_decision(m, acct, s, asof=asof, day=f, quotes=quotes, exposure=0.95,
                                industry=INDUSTRY, params=PARAMS)

    full = plan(CODES[:4])
    assert [o["instrument"] for o in full["sells"] if o["action"] == "EXIT"] == [CODES[3]]
    assert "尾部轮出" in full["sells"][0]["reason"]
    partial = plan([CODES[0], CODES[11]])
    exits = [o for o in partial["sells"] if o["action"] == "EXIT"]
    assert [o["instrument"] for o in exits] == [CODES[11]] and "35%" in exits[0]["reason"]
    quotes[CODES[11]]["change"] = -0.10
    locked = plan([CODES[0], CODES[11]])
    assert not [o for o in locked["sells"] if o["instrument"] == CODES[11]]
    assert any(h["limit_status"] == "LIMIT_DOWN_LOCKED" for h in locked["holds"])


def test_timestamped_quotes_respect_cutoff():
    with pytest.raises(bc.BacktestBlocked, match="quote_after_cutoff"):
        _replay(_market(), quotes=lambda d, s, i: {x: {"close": 10.0, "change": 0.0, "ts": f"{d} 15:00:00"} for x in i})


def test_weekly_replay_writes_both_exposure_modes(tmp_path, provider, quiet):
    cfg = _cfg(tmp_path, provider, _signal(), weekly_replay={"preset": "top5"})
    assert pr.run_portfolio(cfg, mode="weekly")["weekly_replay"]["blocked_reason"] == "industry_map_missing"
    (Path(cfg["paths"]["state_dir"]) / "industry_map.json").write_text(json.dumps({"items": INDUSTRY}))
    res = pr.run_portfolio(cfg, mode="weekly")["weekly_replay"]
    assert res["ok"], res
    assert res["execution_model"]["kind"] == "daily_bar_proxy"
    assert set(res["runs"]) == {"dynamic", "frozen"}
    assert set(res["runs"]["frozen"]["exposure_path"].values()) == {0.95}
    ledger = json.loads((Path(res["report_dir"]) / "ledger_dynamic.json").read_text())
    assert ledger and all(e["signal_asof"] < e["date"] for e in ledger)
    d = res["runs"]["dynamic"]
    stress = d["cost_stress"]
    assert d["total_return"] > stress["x1.5"] > stress["x2"]
    first_eq = float(pd.read_csv(Path(res["report_dir"]) / "nav_dynamic.csv").iloc[0, 1])
    assert stress["x2"] == pytest.approx((d["final_equity"] - d["total_fees"]) / first_eq - 1, abs=1e-4)
    assert 0 < d["turnover"]["avg_per_rebalance"] < 1.5
    assert d["net_excess_return"] == pytest.approx(d["total_return"] - d["benchmark_return"], abs=2e-4)
    assert d["unfilled_rate"] == pytest.approx(1 - d["n_filled"] / d["n_orders"], abs=1e-4)
    assert 0 < d["quote_coverage"]["min"] <= d["quote_coverage"]["avg"] <= 1
    paired = res["dynamic_minus_frozen"]
    assert sum(g["n_weeks"] for g in paired["by_regime"].values()) == len(paired["weeks"])
    assert set(paired["cost_stress_gain"]) == {"x1.5", "x2"}


def test_block_interval_needs_enough_weeks_and_is_reproducible():
    assert wr.block_interval(pd.Series([0.01] * 7))["status"] == "insufficient_weeks"
    x = pd.Series(np.random.default_rng(1).normal(0.002, 0.01, 40))
    a = wr.block_interval(x)
    assert a == wr.block_interval(x) and a["low"] < x.mean() < a["high"]


def test_compare_signals_shares_exposure_path():
    a = bc.BacktestSignal(_signal(CAL[START:START + 40]), None)
    b = bc.BacktestSignal(_signal(CAL[START:START + 40], flip_at=CAL[START + 10]), None)
    out = wr.compare_signals(a, b, _market(), industry=INDUSTRY, params=PARAMS, cash=300_000.0)
    fx = out["frozen_exposure"]
    assert fx["base"]["exposure_path"] == fx["other"]["exposure_path"] == out["dynamic_exposure"]["base"]["exposure_path"]
    assert fx["base"]["final_equity"] != fx["other"]["final_equity"]
    weeks = fx["paired"]["weeks"]
    assert weeks and "frozen" not in fx["paired"]["by_regime"]
    assert all(w["diff"] == pytest.approx(w["other"] - w["base"], abs=2e-5) for w in weeks)


def test_old_protocol_report_is_refreshed(tmp_path, monkeypatch):
    from datetime import datetime

    st = tmp_path / "state"
    st.mkdir()
    (st / "last_portfolio.json").write_text(json.dumps({"finished_at": f"{datetime.now():%Y-%m-%d} 09:00:00",
                                                       "topk_dropout": {"end": "2026-12-15"}}))
    cfg = {"paths": {"state_dir": str(st), "signal_dir": str(tmp_path / "signals")}}
    monkeypatch.setattr(pr, "run_topk_dropout", lambda c: {"ok": False, "status": "blocked", "end": "2026-12-15"})
    res = pr.refresh_portfolio_if_stale(cfg)
    assert res["mode"] == "topk_dropout_incremental" and res["ok"] is False
