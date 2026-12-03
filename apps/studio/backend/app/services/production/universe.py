"""Route 2/6: tradeable universe helpers (main-board only by default)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def code6(instrument: str) -> str:
    inst = str(instrument).upper().replace(".", "")
    if inst.startswith(("SH", "SZ")):
        return inst[2:8]
    digits = "".join(ch for ch in inst if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def is_tradeable(instrument: str, cfg: dict[str, Any]) -> bool:
    raw = code6(instrument)
    if not raw.isdigit() or len(raw) != 6:
        return False
    for pref in cfg.get("market", {}).get("exclude_prefixes") or []:
        if raw.startswith(str(pref)):
            return False
    # default A-share main board
    return raw.startswith(("60", "00"))


def filter_pred_tradeable(pred: pd.DataFrame | pd.Series, cfg: dict[str, Any]) -> pd.DataFrame:
    if isinstance(pred, pd.Series):
        df = pred.to_frame(name="score")
    else:
        df = pred.copy()
        if "score" not in df.columns:
            num = df.select_dtypes("number").columns
            df = df.rename(columns={num[0]: "score"}) if len(num) else df
    if not isinstance(df.index, pd.MultiIndex):
        return df
    mask = [is_tradeable(inst, cfg) for inst in df.index.get_level_values("instrument")]
    return df.loc[mask]
