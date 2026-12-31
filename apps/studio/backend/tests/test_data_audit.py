from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.services.production.data_audit import audit_provider, read_field_window

N_DAYS = 30
PATCHED = 5
CODES = ("SH600000", "SH600001", "SZ000001", "SH000300")


def _write_bin(root: Path, code: str, field: str, start: int, values: np.ndarray) -> None:
    d = root / "features" / code.lower()
    d.mkdir(parents=True, exist_ok=True)
    np.concatenate([[float(start)], values]).astype("<f4").tofile(d / f"{field}.day.bin")


def _make_provider(root: Path, *, patched: int = PATCHED, drop_last_for: str | None = None) -> list[str]:
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-11-02", periods=N_DAYS)]
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("\n".join(days) + "\n", encoding="utf-8")
    inst = root / "instruments"
    inst.mkdir()
    (inst / "all.txt").write_text(
        "".join(f"{c}\t{days[0]}\t{days[-1]}\n" for c in CODES), encoding="utf-8"
    )
    (inst / "csi300.txt").write_text(
        "".join(f"{c}\t{days[0]}\t{days[-1]}\n" for c in CODES[:2]), encoding="utf-8"
    )
    rng = np.random.default_rng(0)
    for k, code in enumerate(CODES):
        n = N_DAYS - 1 if code == drop_last_for else N_DAYS
        raw_close = 10.0 + k + np.cumsum(rng.normal(0, 0.1, n))
        factor = np.full(n, 0.5)
        close = raw_close * factor
        volume = rng.uniform(1e5, 2e5, n)
        vwap = close * (1 + rng.uniform(-0.01, 0.01, n))
        amount = 0.1 * vwap * volume
        change = np.concatenate([[np.nan], close[1:] / close[:-1] - 1])
        if patched:
            amount[-patched:] = close[-patched:] * volume[-patched:]
            vwap[-patched:] = close[-patched:]
            factor[-patched:] = 1.0
        for field, arr in {
            "open": close,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": volume,
            "amount": amount,
            "factor": factor,
            "vwap": vwap,
            "change": change,
        }.items():
            _write_bin(root, code, field, 0, arr)
    return days


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*") if p.is_file()}


def test_flags_exactly_patched_days_and_is_read_only(tmp_path):
    root = tmp_path / "cn_data"
    days = _make_provider(root)
    before = _snapshot(root)
    rep = audit_provider(root, days=20, baseline_end=days[-PATCHED - 1], pools=["csi300"])
    assert _snapshot(root) == before
    assert rep["ok"]
    assert rep["flagged_days"] == days[-PATCHED:]
    assert rep["first_flagged_day"] == days[-PATCHED]
    flags = {r["day"]: r["flags"] for r in rep["days"]}
    for d in days[-PATCHED:]:
        assert {"amount_unit_break", "vwap_equals_close", "factor_reset_to_one"} <= set(flags[d])
    assert "factor_discontinuity" in flags[days[-PATCHED]]
    assert abs(rep["baseline"]["amount_ratio_median"] - 0.1) < 1e-3
    assert rep["benchmark"]["code"] == "SH000300"
    assert rep["benchmark"]["factor"][-1] == 1.0


def test_clean_provider_has_no_flags(tmp_path):
    root = tmp_path / "cn_data"
    days = _make_provider(root, patched=0)
    rep = audit_provider(root, days=20, baseline_end=days[-6], pools=["csi300"])
    assert rep["flagged_days"] == []


def test_missing_pool_member_reports_low_coverage(tmp_path):
    root = tmp_path / "cn_data"
    days = _make_provider(root, patched=0, drop_last_for="SH600001")
    rep = audit_provider(root, days=10, baseline_end=days[-6], pools=["csi300"])
    last = rep["days"][-1]
    assert last["pools"]["csi300"] == {"expected": 2, "present": 1, "coverage": 0.5}
    assert "low_coverage:csi300" in last["flags"]
    assert rep["flagged_days"] == [days[-1]]


def test_read_field_window_pads_outside_bin_span(tmp_path):
    _write_bin(tmp_path, "SH600000", "close", 3, np.array([1.0, 2.0, 3.0]))
    out = read_field_window(tmp_path, "SH600000", "close", 1, 7)
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert list(out[2:5]) == [1.0, 2.0, 3.0]
    assert np.isnan(out[5:]).all()
    assert np.isnan(read_field_window(tmp_path, "SH600009", "close", 0, 2)).all()


def _wide(root: Path, n: int = 100):
    import shutil

    from app.services.production.data_audit import calibrate_contract

    days = _make_provider(root, patched=0)
    codes = [f"SH6{i:05d}" for i in range(100, 100 + n)]
    for i, c in enumerate(codes):
        shutil.copytree(root / "features" / CODES[i % 3].lower(), root / "features" / c.lower())
    line = lambda cs: "".join(f"{c}\t{days[0]}\t{days[-1]}\n" for c in cs)
    (root / "instruments/all.txt").write_text(line([*codes, "SH000300"]))
    for pool in ("csi300", "csi800"):
        (root / "instruments" / f"{pool}.txt").write_text(line(codes))
    return days, codes, calibrate_contract(root, start=days[0], end=days[14], source="test")


def _edit(root: Path, code: str, field: str, fn) -> None:
    f = root / "features" / code.lower() / f"{field}.day.bin"
    x = np.fromfile(f, dtype="<f4")
    fn(x[1:])
    x.tofile(f)


def _audit(root, contract, **kw):
    from app.services.production.data_audit import contract_audit

    return contract_audit(root, contract=contract, **{"holdings": (), **kw})


def test_contract_audit_passes_clean_and_counts_every_field(tmp_path):
    days, codes, contract = _wide(tmp_path / "p")
    rep = _audit(tmp_path / "p", contract, execution=("csi800", lambda c: c != codes[0]))
    assert rep["status"] == "ok", rep["blocked"] + rep["degraded"]
    sc = rep["sessions"][0]["scopes"]
    assert set(sc) == {"all", "csi300", "csi800", "execution", "holdings", "benchmark"}
    assert sc["csi800"]["fields"]["amount"]["expected"] == 100 and sc["execution"]["expected"] == 99
    assert _audit(tmp_path / "p", None)["blocked"] == ["unknown_baseline"]
    assert _audit(tmp_path / "p", contract, holdings=None)["degraded"] == ["holdings_unverified"]


def test_whole_field_missing_blocks_even_with_full_close(tmp_path):
    root = tmp_path / "p"
    days, codes, contract = _wide(root)
    for c in codes:
        _edit(root, c, "amount", lambda x: x.__setitem__(-1, np.nan))
    rep = _audit(root, contract)
    f = rep["sessions"][0]["scopes"]["csi800"]["fields"]
    assert f["close"]["valid"] == 100 and f["amount"]["valid"] == 0 and f["amount"]["unknown"] == 100
    assert rep["status"] == "blocked" and f"field_all_missing:csi800:amount:{days[-1]}" in rep["blocked"]


def test_only_one_instrument_updated_is_rejected(tmp_path):
    root = tmp_path / "p"
    days, codes, contract = _wide(root)
    for c in codes[1:]:
        _edit(root, c, "close", lambda x: x.__setitem__(-1, np.nan))
    rep = _audit(root, contract, suspensions={days[-1]: [codes[1]]})
    close = rep["sessions"][0]["scopes"]["csi800"]["fields"]["close"]
    assert f"low_coverage:csi800:close:{days[-1]}" in rep["blocked"]
    assert (close["expected"], close["valid"], close["verified_suspension"]) == (100, 1, 1)
    assert close["denominator_after_exceptions"] == 99


def test_empty_pool_and_stale_membership_block(tmp_path):
    root = tmp_path / "p"
    days, codes, contract = _wide(root)
    (root / "instruments/csi300.txt").write_text("")
    (root / "instruments/csi800.txt").write_text("".join(f"{c}\t{days[0]}\t{days[-2]}\n" for c in codes))
    rep = _audit(root, contract)
    assert "empty_pool:csi300" in rep["blocked"] and f"stale_membership:csi800:{days[-2]}" in rep["blocked"]


def test_window_wide_unit_error_cannot_hide_in_its_own_median(tmp_path):
    root = tmp_path / "p"
    days, codes, contract = _wide(root)
    for c in codes:
        _edit(root, c, "amount", lambda x: x.__imul__(10))
    rep = _audit(root, contract, days=5)
    assert {f"amount_unit_break:{d}" for d in days[-5:]} <= set(rep["blocked"])
    assert rep["anomalies"] and rep["anomalies"][0]["rule"] == "vwap_unit_mismatch"


def test_missing_and_future_sessions_and_tampered_contract(tmp_path):
    import json

    from app.services.production.data_audit import load_contract

    root = tmp_path / "p"
    days, _, contract = _wide(root, n=10)
    assert f"future_session:{days[-1]}" in _audit(root, contract, target_session=days[-2])["blocked"]
    assert "missing_session:2099-01-01" in _audit(root, contract, target_session="2099-01-01")["blocked"]
    path = tmp_path / "c.json"
    path.write_text(json.dumps(contract))
    assert load_contract(path) == json.loads(path.read_text())
    path.write_text(json.dumps({**contract, "amount_ratio_median": 1.0}))
    assert load_contract(path) is None


def test_impact_table_lists_cells_and_influence(tmp_path):
    from app.services.production.data_audit import impact_table

    a, b = tmp_path / "a", tmp_path / "b"
    days = _make_provider(a, patched=2)
    _make_provider(b, patched=0)
    t = impact_table(a, b, start=days[0], end=days[-1])
    assert t["sessions"] == days[-2:] and set(t["fields"]) == {"amount", "factor", "vwap"}
    assert t["rows"][0]["rebuildable"] and t["feature_influence_until"] == days[-1]
    assert t["influence_sessions_beyond_calendar"] == 60 + 10 + 5


def test_audit_cli_modes_stay_read_only(tmp_path, monkeypatch):
    import importlib.util
    import json
    import sys

    root = tmp_path / "p"
    days, codes, _ = _wide(root, n=20)
    before = _snapshot(root)
    spec = importlib.util.spec_from_file_location(
        "audit_cli", Path(__file__).resolve().parents[2] / "scripts" / "audit_cn_data_contract.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["audit", "--provider", str(root), *argv])
        return cli.main()

    contract, rep, imp = (tmp_path / f"{n}.json" for n in ("c", "r", "i"))
    assert run("--calibrate", days[0], days[14], "--out", str(contract)) == 0
    assert run("--contract", str(contract), "--days", "2", "--holdings-verified", "--out", str(rep)) == 0
    body = json.loads(rep.read_text())
    assert body["status"] == "ok" and body["data_version"].startswith("dv1-")
    assert run("--contract", str(tmp_path / "none.json"), "--out", str(rep)) == 2
    assert run("--impact-against", str(root), "--since", days[0], "--out", str(imp)) == 0
    body = json.loads(imp.read_text())
    assert body["new_version"] == body["old_version"] and not body["rows"]
    assert run("--contract", str(contract), "--out", str(root / "x.json")) == 1
    assert _snapshot(root) == before


def test_admission_cache_is_bound_to_content_and_rechecks_future(tmp_path):
    import json
    from datetime import datetime

    from app.services.production import admission

    root, state = tmp_path / "p", tmp_path / "state"
    state.mkdir()
    days, codes, contract = _wide(root, n=20)
    cal = tmp_path / "cal.txt"
    cal.write_text("\n".join([*days, "2099-01-01"]))
    cpath = tmp_path / "c.json"
    cpath.write_text(json.dumps(contract))
    cfg = {"paths": {"provider_uri": str(root), "state_dir": str(state)},
           "market": {"instruments": "csi300", "execution_instruments": "csi800"},
           "data": {"contract": str(cpath), "admission_days": 1, "exchange_calendar": str(cal)}}
    early = admission.admit(cfg, now=datetime.fromisoformat(f"{days[-1]} 10:00"), held=[])
    assert f"future_session:{days[-1]}" in early["blocked"]
    late = admission.admit(cfg, now=datetime.fromisoformat(f"{days[-1]} 17:00"), held=[])
    assert late["status"] == "ok" and late["key"] == early["key"]
    for c in codes:
        _edit(root, c, "amount", lambda x: x.__setitem__(-1, np.nan))
    changed = admission.admit(cfg, now=datetime.fromisoformat(f"{days[-1]} 17:00"), held=[])
    assert changed["status"] == "blocked" and changed["data_version"] != late["data_version"]


def test_admission_cache_misses_when_benchmark_or_holdings_change(tmp_path):
    import json
    from datetime import datetime

    from app.services.production import admission

    root, state = tmp_path / "p", tmp_path / "state"
    state.mkdir()
    days, codes, contract = _wide(root, n=20)
    cal = tmp_path / "cal.txt"
    cal.write_text("\n".join([*days, "2099-01-01"]))
    cpath = tmp_path / "c.json"
    cpath.write_text(json.dumps(contract))
    cfg = {"paths": {"provider_uri": str(root), "state_dir": str(state)},
           "market": {"instruments": "csi300", "execution_instruments": "csi800", "benchmark": "SH000300"},
           "data": {"contract": str(cpath), "admission_days": 1, "exchange_calendar": str(cal)}}
    now = datetime.fromisoformat(f"{days[-1]} 17:00")
    ok = admission.admit(cfg, now=now, held=[])
    assert ok["status"] == "ok"
    cfg["market"]["benchmark"] = "SH000905"
    hot = admission.admit(cfg, now=now, held=[])
    cold_dir = tmp_path / "cold"
    cold_dir.mkdir()
    cold = admission.admit({**cfg, "paths": {**cfg["paths"], "state_dir": str(cold_dir)}}, now=now, held=[])
    assert hot["status"] == cold["status"] == "blocked"
    assert any(x.startswith("benchmark_missing") for x in hot["blocked"])
    assert set(hot["blocked"]) == set(cold["blocked"])
    cfg["market"]["benchmark"] = "SH000300"
    restored = admission.admit(cfg, now=now, held=[])
    assert restored["status"] == "ok"
    unknown = admission.admit(cfg, now=now, held=None)
    empty = admission.admit(cfg, now=now, held=[])
    assert "holdings_unverified" in unknown["degraded"]
    assert empty["status"] == "ok" and "holdings_unverified" not in empty.get("degraded", [])
    (state / "data_admission.json").write_text("{", encoding="utf-8")
    broken = admission.admit(cfg, now=now, held=[])
    assert broken["status"] == "ok"


def test_holdings_lookup_never_creates_a_database(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db import database
    from app.services.production import admission

    db = tmp_path / "none.db"
    engine = create_engine(f"sqlite:///{db}")
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine))
    assert admission.holdings() is None and not db.exists()


def _adm(tmp_path, monkeypatch, bench="SH000905"):
    import json
    from datetime import datetime

    from app.services.production import admission

    root, state = tmp_path / "p", tmp_path / "state"
    state.mkdir()
    days, codes, contract = _wide(root, n=20)
    cal = tmp_path / "cal.txt"
    cal.write_text("\n".join([*days, "2099-01-01"]))
    cpath = tmp_path / "c.json"
    cpath.write_text(json.dumps(contract))
    cfg = {"paths": {"provider_uri": str(root), "state_dir": str(state)},
           "market": {"instruments": "csi300", "execution_instruments": "csi800", "benchmark": bench},
           "data": {"contract": str(cpath), "admission_days": 1, "exchange_calendar": str(cal)}}
    calls, real = [], admission.contract_audit
    monkeypatch.setattr(admission, "contract_audit", lambda *a, **k: calls.append(1) or real(*a, **k))
    now = datetime.fromisoformat(f"{days[-1]} 17:00")
    return cfg, (lambda held=(), at=now: admission.admit(cfg, now=at, held=None if held is None else list(held))), \
        state / "data_admission.json", calls, days


def _tamper(how, rep):
    import json

    static = rep.get("static") if isinstance(rep.get("static"), dict) else {}
    both = [rep, static]
    if how == "drop_blocked":
        rep.pop("blocked")
    elif how == "clear_blocked":
        rep["blocked"] = []
    elif how == "clear_and_ok":
        rep.update(blocked=[], status="ok")
    elif how == "status":
        rep["status"] = "ok"
    elif how == "drop_calendar_end":
        rep.pop("calendar_end")
    elif how == "string_list":
        rep["blocked"] = "benchmark_missing"
    elif how == "truncate":
        return json.dumps(rep)[:200]
    elif how == "not_object":
        return "[]"
    elif how == "old_digest":
        for r in both:
            r.update(blocked=[], status="ok")
    elif how == "static_drop":
        static.pop("blocked", None)
        rep.pop("blocked")
    elif how == "contract":
        for r in both:
            r["contract_digest"] = "other"
    elif how == "version":
        rep["data_version"] = "dv1-other"
    return json.dumps(rep)


@pytest.mark.parametrize("how", ["drop_blocked", "clear_blocked", "clear_and_ok", "status", "drop_calendar_end",
                                 "string_list", "truncate", "not_object", "old_digest", "static_drop", "contract",
                                 "version"])
def test_tampered_admission_cache_is_reaudited(tmp_path, monkeypatch, how):
    import json

    _, admit, f, calls, _ = _adm(tmp_path, monkeypatch)
    cold = admit()
    assert cold["status"] == "blocked" and len(calls) == 1
    f.write_text(_tamper(how, json.loads(f.read_text())))
    again = admit()
    assert again["status"] == "blocked" and again["blocked"] == cold["blocked"]
    assert again["calendar_end"] == cold["calendar_end"] and again["contract_digest"] == cold["contract_digest"]
    assert again["data_version"] == cold["data_version"]
    assert len(calls) == 2 and again["cache"]["hit"] is False and again["cache"]["rejected"]


def test_intact_admission_cache_hits_and_recomputes_dynamic_fields(tmp_path, monkeypatch):
    from datetime import datetime

    _, admit, f, calls, days = _adm(tmp_path, monkeypatch, bench="SH000300")
    monkeypatch.setenv("QLIB_JOB_RUN_ID", "run-1")
    early = admit(at=datetime.fromisoformat(f"{days[-1]} 10:00"))
    assert early["status"] == "blocked" and early["static"]["status"] == "ok"
    monkeypatch.setenv("QLIB_JOB_RUN_ID", "run-2")
    late = admit()
    assert len(calls) == 1 and late["cache"]["hit"] and late["status"] == "ok" and late["blocked"] == []
    assert late["job_run_id"] == "run-2" and late["target"]["target"] == days[-1]
    unknown = admit(held=None)
    assert len(calls) == 2 and "holdings_unverified" in unknown["degraded"]
    assert admit(held=None)["cache"]["hit"] and len(calls) == 2
    assert admit()["status"] == "ok" and len(calls) == 3


@pytest.mark.parametrize("fault", ["raise", "malformed"])
def test_failed_reaudit_blocks(tmp_path, monkeypatch, fault):
    import json

    from app.services.production import admission

    _, admit, f, calls, _ = _adm(tmp_path, monkeypatch, bench="SH000300")
    assert admit()["status"] == "ok"
    rep = json.loads(f.read_text())
    rep.pop("calendar_end")
    f.write_text(json.dumps(rep))

    def bad(*a, **k):
        if fault == "raise":
            raise OSError("disk")
        return {"status": "ok"}

    monkeypatch.setattr(admission, "contract_audit", bad)
    out = admit()
    assert out["status"] == "blocked" and out["blocked"][0].startswith("audit_failed")
    assert admission.summary(out)["status"] == "blocked"


def test_interrupted_and_concurrent_cache_writes_stay_consistent(tmp_path, monkeypatch):
    import json
    from concurrent.futures import ThreadPoolExecutor

    from app.services.production import admission

    _, admit, f, calls, _ = _adm(tmp_path, monkeypatch)
    cold = admit()
    kept = f.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(admission.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("crash")))
        with pytest.raises(OSError):
            admit()
    assert f.read_bytes() == kept and [p.name for p in f.parent.iterdir() if ".tmp" in p.name] == []
    with ThreadPoolExecutor(6) as ex:
        outs = list(ex.map(lambda _: admit(), range(12)))
    assert all(o["blocked"] == cold["blocked"] for o in outs)
    assert json.loads(f.read_text())["status"] == "blocked" and admit()["cache"]["hit"]
