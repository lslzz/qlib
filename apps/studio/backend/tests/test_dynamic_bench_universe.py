from __future__ import annotations

from pathlib import Path

from app.services.production.dynamic_bench import bench_market, ddgda_meta_settings, ddgda_working_dir


def _cfg(tmp_path: Path, bench_inst: str | None = "csi300") -> dict:
    caps = {"instruments": bench_inst} if bench_inst else {}
    return {
        "market": {"instruments": "csi300", "train_instruments": "csi800"},
        "capabilities": {"dynamic_bench": caps},
        "paths": {"state_dir": str(tmp_path)},
    }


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
    other = tmp_path / "ddgda_csi800_s40_20261221092013"
    other.mkdir()
    (other / "handler_proxy.pkl").write_bytes(b"x")

    fresh = ddgda_working_dir(_cfg(tmp_path), 40)
    assert fresh.name.startswith("ddgda_csi300_s40_")
    assert fresh.is_dir()

    (fresh / "handler_proxy.pkl").write_bytes(b"x")
    assert ddgda_working_dir(_cfg(tmp_path), 40) == fresh
