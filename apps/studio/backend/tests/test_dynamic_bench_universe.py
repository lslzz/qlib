from __future__ import annotations

from pathlib import Path

from app.services.production.dynamic_bench import bench_market, ddgda_working_dir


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
