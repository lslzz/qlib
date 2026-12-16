#!/usr/bin/env python3
"""Resample collected CSI300 1min CSVs onto a 1-minute grid and dump a qlib pack."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

CSV_DIR = Path("/data/ai/qlib/qlib_data/cn_data_1min_latest_csv")
NORM_DIR = Path("/data/ai/qlib/qlib_data/cn_data_1min_latest_csv_norm")
QLIB_DIR = Path("/data/ai/qlib/qlib_data/cn_data_1min_latest")
STATE = Path("/data/ai/qlib/apps/studio/storage/production/state/last_1min_dump.json")


def _norm_one(path: Path) -> dict:
    df = pd.read_csv(path)
    if df.empty:
        return {"file": path.name, "rows": 0}
    df["date"] = pd.to_datetime(df["date"]).dt.floor("min")
    g = (
        df.groupby("date", as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            factor=("factor", "last"),
        )
        .sort_values("date")
    )
    g.insert(1, "symbol", str(df["symbol"].iloc[0]).upper())
    g["date"] = g["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out = NORM_DIR / path.name
    g.to_csv(out, index=False)
    return {
        "file": path.name,
        "rows": int(len(g)),
        "start": g["date"].iloc[0],
        "end": g["date"].iloc[-1],
    }


def main() -> None:
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(CSV_DIR.glob("*.csv"))
    stats = [_norm_one(p) for p in files]
    import sys

    scripts_dir = Path("/data/ai/qlib/scripts")
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from dump_bin import DumpDataAll

    DumpDataAll(
        data_path=str(NORM_DIR),
        qlib_dir=str(QLIB_DIR),
        freq="1min",
        max_workers=1,
        date_field_name="date",
        symbol_field_name="symbol",
        include_fields="open,high,low,close,volume,factor",
    ).dump()
    cal = QLIB_DIR / "calendars" / "1min.txt"
    lines = [ln.strip() for ln in cal.read_text(encoding="utf-8").splitlines() if ln.strip()] if cal.exists() else []
    summary = {
        "ok": bool(lines),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_csv": len(files),
        "qlib_dir": str(QLIB_DIR),
        "calendar_start": lines[0] if lines else None,
        "calendar_end": lines[-1] if lines else None,
        "n_calendar": len(lines),
        "sample": stats[:3],
    }
    STATE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
