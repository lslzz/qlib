from __future__ import annotations

from pathlib import Path

from app.services.production.dynamic_bench import (
    bench_market,
    ddgda_meta_settings,
    ddgda_working_dir,
    rolling_horizon,
)


def _cfg(tmp_path: Path, bench_inst: str | None = "csi300") -> dict:
    caps = {"instruments": bench_inst} if bench_inst else {}
    return {
        "market": {"instruments": "csi300", "train_instruments": "csi800"},
        "capabilities": {"dynamic_bench": caps},
        "paths": {"state_dir": str(tmp_path)},
        "label": {"expression": "Ref($close, -5) / Ref($close, -1) - 1", "horizon_days": 5},
    }


def test_rolling_horizon_reproduces_production_label():
    import pytest

    cfg = {"label": {"expression": "Ref($close, -5) / Ref($close, -1) - 1"}}
    h = rolling_horizon(cfg)
    assert h == 4
    # qlib.contrib.rolling.base.Rolling.basic_task rewrites the label with this template
    assert "Ref($close, -{}) / Ref($close, -1) - 1".format(h + 1) == cfg["label"]["expression"]
    with pytest.raises(ValueError):
        rolling_horizon({"label": {"expression": "Mean($close, 5) / $close - 1"}})


def test_bench_market_prefers_dynamic_bench_override(tmp_path: Path):
    assert bench_market(_cfg(tmp_path)) == "csi300"
    assert bench_market(_cfg(tmp_path, None)) == "csi800"


def test_ddgda_meta_settings_sliding_and_legacy():
    caps = {
        "ddgda_meta_window": "sliding",
        "ddgda_train_start": "2016-01-01",
        "ddgda_meta_1st_train_end": "2020-12-31",
        "train_start": "2008-01-01",
    }
    meta = ddgda_meta_settings(caps, test_start="2024-01-01")
    assert meta == {
        "train_start": "2016-01-01",
        "meta_1st_train_end": "2020-12-31",
        "sliding": True,
        "segments": "2024-01-01",
    }

    legacy = ddgda_meta_settings({"train_start": "2008-01-01"}, test_start="2019-01-01")
    assert legacy["sliding"] is False
    assert legacy["segments"] == 0.62
    assert legacy["train_start"] == "2008-01-01"
    assert legacy["meta_1st_train_end"] == "2016-12-31"


def test_ddgda_working_dir_never_reuses_other_universe(tmp_path: Path):
    legacy = tmp_path / "ddgda_s40_20261221092013"
    legacy.mkdir()
    (legacy / "handler_proxy.pkl").write_bytes(b"x")
    other = tmp_path / "ddgda_csi800_h4_s40_20261221092013"
    other.mkdir()
    (other / "handler_proxy.pkl").write_bytes(b"x")
    old_label = tmp_path / "ddgda_csi300_s40_20261221113441"
    old_label.mkdir()
    (old_label / "internal_data_s40.pkl").write_bytes(b"x")

    fresh = ddgda_working_dir(_cfg(tmp_path), 40)
    assert fresh.name.startswith("ddgda_csi300_h4_s40_")
    assert fresh.is_dir()

    (fresh / "handler_proxy.pkl").write_bytes(b"x")
    assert ddgda_working_dir(_cfg(tmp_path), 40) == fresh


def test_ddgda_cache_follows_data_and_segments(tmp_path: Path):
    prov = tmp_path / "prov"
    (prov / "calendars").mkdir(parents=True)
    (prov / "calendars" / "day.txt").write_text("2026-12-28\n")
    (prov / "instruments").mkdir()
    (prov / "instruments" / "csi300.txt").write_text("SH600000\t2026-12-28\t2026-12-28\n")
    cfg = _cfg(tmp_path)
    cfg["paths"]["provider_uri"] = str(prov)
    first = ddgda_working_dir(cfg, 40)
    (first / "handler_proxy.pkl").write_bytes(b"x")
    assert ddgda_working_dir(cfg, 40) == first
    (prov / "instruments" / "csi300.txt").write_text("SH600001\t2026-12-28\t2026-12-28\n")
    second = ddgda_working_dir(cfg, 40)
    assert second != first
    (second / "handler_proxy.pkl").write_bytes(b"x")
    cfg["capabilities"]["dynamic_bench"]["ddgda_segments"] = {"train": ["2016-01-01", "2022-12-31"]}
    assert ddgda_working_dir(cfg, 40) != second
