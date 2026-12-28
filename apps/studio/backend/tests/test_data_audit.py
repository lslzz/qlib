from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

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
        amount = 0.1 * close * volume
        vwap = close * (1 + rng.uniform(0.002, 0.01, n))
        change = np.concatenate([[np.nan], close[1:] / close[:-1] - 1])
        if patched:
            amount[-patched:] = close[-patched:] * volume[-patched:]
            vwap[-patched:] = close[-patched:]
            factor[-patched:] = 1.0
        for field, arr in {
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
