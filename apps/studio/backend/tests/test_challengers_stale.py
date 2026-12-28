from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from app.services.production import challengers as ch


def _pred(end: str) -> pd.DataFrame:
    days = pd.bdate_range(end=end, periods=3)
    idx = pd.MultiIndex.from_product([days, ["SH600000", "SZ000001"]], names=["datetime", "instrument"])
    return pd.DataFrame({"score": range(len(idx))}, index=idx, dtype=float)


def _dump(path: Path, df: pd.DataFrame) -> None:
    with path.open("wb") as f:
        pickle.dump(df, f)


def test_stale_candidates_are_excluded_from_eval_and_promotion(tmp_path: Path, monkeypatch):
    signal_dir = tmp_path / "signals"
    signal_dir.mkdir()
    champ_path = signal_dir / "pred_latest.pkl"
    _dump(champ_path, _pred("2026-12-18"))
    _dump(signal_dir / "pred_a360.pkl", _pred("2026-12-18"))
    _dump(signal_dir / "pred_ddgda.pkl", _pred("2025-02-12"))

    cfg = {"paths": {"signal_dir": str(signal_dir), "report_dir": str(tmp_path / "reports")}}
    evaluated: list[str] = []

    def _fake_gate(_cfg, champion, challenger, _evo):
        evaluated.append(ch._pred_asof(challenger))
        return {"promote": False, "reason": "reject:not_better", "long": None,
                "short": {"status": "ok", "challenger": {"ic_main_board": {"ic_mean": 0.05}}}}

    monkeypatch.setattr(ch, "_evo_cfg", lambda _c: {})
    monkeypatch.setattr(ch, "signal_pred_path", lambda _c: champ_path)
    monkeypatch.setattr(ch, "gate_pair", _fake_gate)
    monkeypatch.setattr(ch, "state_path", lambda _c, name: tmp_path / name)

    out = ch.run_signal_challengers(cfg, names=["alpha360", "ddgda"])

    assert out["champion_asof"] == "2026-12-18"
    ddgda = out["candidates"]["ddgda"]
    assert ddgda["stale"] is True and ddgda["promote"] is False
    assert ddgda["gate_reason"] == "stale:2025-02-12<2026-12-18"
    assert "eval" not in ddgda
    assert out["candidates"]["alpha360"]["asof"] == "2026-12-18"
    assert "2025-02-12" not in evaluated
    assert out["decision"] == "kept_champion"
