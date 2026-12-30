from __future__ import annotations

import json
import pickle
from pathlib import Path

from app.services.production import online


def _cfg(tmp_path: Path, calendar: list[str] | None, asof: str) -> dict:
    provider = tmp_path / "provider"
    if calendar is not None:
        (provider / "calendars").mkdir(parents=True)
        (provider / "calendars" / "day.txt").write_text("\n".join(calendar) + "\n", encoding="utf-8")
    signals = tmp_path / "signals"
    (signals / "models").mkdir(parents=True)
    (signals / "models" / "lightgbm.pkl").write_bytes(pickle.dumps({}))
    (signals / "pred_latest.pkl").write_bytes(pickle.dumps({}))
    (signals / "pred_latest.meta.json").write_text(json.dumps({"asof": asof}), encoding="utf-8")
    return {
        "paths": {"provider_uri": str(provider), "signal_dir": str(signals)},
        "online": {"mode": "auto", "max_signal_age_days": 2, "retrain_weekday": 99},
    }


def test_friday_signal_on_monday_is_one_session_and_incremental(tmp_path):
    cfg = _cfg(tmp_path, ["2026-12-24", "2026-12-25", "2026-12-28"], "2026-12-25")
    assert online._signal_age_days(cfg) == 1.0
    assert online.need_retrain(cfg) == (False, "incremental_ok")


def test_holiday_gap_counts_sessions_not_calendar_days(tmp_path):
    cfg = _cfg(tmp_path, ["2026-09-30", "2026-10-08"], "2026-09-30")
    assert online._signal_age_days(cfg) == 1.0


def test_patch_not_landed_yet_is_zero_sessions(tmp_path):
    cfg = _cfg(tmp_path, ["2026-12-24", "2026-12-25"], "2026-12-25")
    assert online._signal_age_days(cfg) == 0.0


def test_three_missed_sessions_still_flags_stale(tmp_path):
    cfg = _cfg(tmp_path, ["2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"], "2026-12-22")
    assert online._signal_age_days(cfg) == 3.0
    retrain, reason = online.need_retrain(cfg)
    assert retrain and reason.startswith("stale_or_unknown_age")


def test_without_calendar_age_is_unknown(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, None, "2026-12-25")

    class _Fixed(online.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 28, 20, 40)

    monkeypatch.setattr(online, "datetime", _Fixed)
    assert online._signal_age_days(cfg) is None
    assert online.need_retrain(cfg) == (False, "unknown_signal_age")
