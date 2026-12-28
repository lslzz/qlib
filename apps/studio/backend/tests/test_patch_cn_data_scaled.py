from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "patch_cn_data_today_scaled.py"
DAYS = ["2026-12-21", "2026-12-22", "2026-12-23"]


@pytest.fixture()
def patch_mod(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("patch_cn_data_today_scaled_t", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root = tmp_path / "cn_data"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("\n".join(DAYS) + "\n", encoding="utf-8")
    monkeypatch.setattr(mod, "CN_DATA", root)
    return mod, root


def _bin(root: Path, sym: str, field: str, start: int, vals: list[float]) -> None:
    d = root / "features" / sym
    d.mkdir(parents=True, exist_ok=True)
    np.array([float(start), *vals], dtype="<f4").tofile(d / f"{field}.day.bin")


def _seed(root: Path, sym: str = "sh600000", *, end_idx: int = 2, volume: float = 5000.0) -> None:
    n = end_idx + 1
    _bin(root, sym, "close", 0, [9.0] * (n - 1) + [10.0])
    _bin(root, sym, "volume", 0, [4000.0] * (n - 1) + [volume])
    _bin(root, sym, "factor", 0, [0.5] * n)
    _bin(root, sym, "adjclose", 0, [140.0] * (n - 1) + [140.0])


def _sina(mod, monkeypatch, prev_close=20.0, today_close=21.0, prev_vol=1e6, today_vol=1.5e6):
    rows = [
        {"day": DAYS[-1], "open": prev_close, "high": prev_close, "low": prev_close, "close": prev_close, "volume": prev_vol},
        {"day": "2026-12-24", "open": 20.5, "high": 21.5, "low": 20.0, "close": today_close, "volume": today_vol},
    ]
    monkeypatch.setattr(mod, "fetch_sina_days", lambda code, **k: rows)


def test_row_anchors_to_prev_day_without_fabricating_units(patch_mod, monkeypatch):
    mod, root = patch_mod
    _seed(root)
    _sina(mod, monkeypatch)
    row = mod.build_scaled_row("SH600000", "2026-12-24", DAYS[-1], 2)
    assert row is not None
    assert row["close"] == pytest.approx(10.0 * 21.0 / 20.0)
    assert row["open"] == pytest.approx(10.0 * 20.5 / 20.0)
    assert row["volume"] == pytest.approx(5000.0 * 1.5)
    assert row["factor"] == pytest.approx(0.5)
    assert row["adjclose"] == pytest.approx(row["close"] * 14.0)
    assert row["change"] == pytest.approx(0.05)
    assert math.isnan(row["amount"])
    assert row["vwap"] == pytest.approx(row["close"])


def test_row_rejected_when_bin_does_not_end_on_prev_day(patch_mod, monkeypatch):
    mod, root = patch_mod
    _seed(root, end_idx=1)
    _sina(mod, monkeypatch)
    assert mod.build_scaled_row("SH600000", "2026-12-24", DAYS[-1], 2) is None


def test_row_rejected_when_prev_volume_missing(patch_mod, monkeypatch):
    mod, root = patch_mod
    _seed(root, volume=0.0)
    _sina(mod, monkeypatch)
    assert mod.build_scaled_row("SH600000", "2026-12-24", DAYS[-1], 2) is None


def test_row_rejected_when_sina_lacks_prev_day(patch_mod, monkeypatch):
    mod, root = patch_mod
    _seed(root)
    monkeypatch.setattr(
        mod,
        "fetch_sina_days",
        lambda code, **k: [{"day": "2026-12-24", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}],
    )
    assert mod.build_scaled_row("SH600000", "2026-12-24", DAYS[-1], 2) is None


def test_qlib_value_on_rejects_nan_and_out_of_span(patch_mod):
    mod, root = patch_mod
    _bin(root, "sh600001", "close", 1, [float("nan"), 3.0])
    assert mod.qlib_value_on("SH600001", "close", 1) is None
    assert mod.qlib_value_on("SH600001", "close", 2) == pytest.approx(3.0)
    assert mod.qlib_value_on("SH600001", "close", 0) is None
    assert mod.qlib_value_on("SH600001", "close", 3) is None
