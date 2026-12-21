from __future__ import annotations

import pandas as pd

from app.services.production.rolling_online import _dedupe_signals


def test_dedupe_signals_keeps_newer_copy_of_overlapping_day():
    idx = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2026-12-16"), "SH600000"),
            (pd.Timestamp("2026-12-17"), "SH600000"),
            (pd.Timestamp("2026-12-17"), "SH600000"),
            (pd.Timestamp("2026-12-18"), "SH600000"),
        ],
        names=["datetime", "instrument"],
    )
    s = pd.Series([0.1, 0.2, 0.3, 0.4], index=idx)

    out = _dedupe_signals(s)

    assert not out.index.has_duplicates
    assert len(out) == 3
    assert out.loc[(pd.Timestamp("2026-12-17"), "SH600000")] == 0.3
    assert _dedupe_signals(None) is None
