#!/usr/bin/env python3
"""Collect recent CSI300 1-minute bars into CSV for dump_bin (does not touch 2021 pack)."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

INSTRUMENTS = Path("/data/ai/qlib/qlib_data/cn_data/instruments/csi300.txt")
OUT_DIR = Path("/data/ai/qlib/qlib_data/cn_data_1min_latest_csv")
STATE = Path("/data/ai/qlib/apps/studio/storage/production/state/last_1min_collect.json")
HEADERS = {"User-Agent": "Mozilla/5.0"}


def current_csi300() -> list[str]:
    codes = []
    for line in INSTRUMENTS.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2] >= "2026-12-01":
            codes.append(parts[0].strip().upper())
    return codes


def yahoo_symbol(code: str) -> str:
    body = code[2:]
    return f"{body}.SS" if code.startswith("SH") else f"{body}.SZ"


def sina_symbol(code: str) -> str:
    return ("sh" if code.startswith("SH") else "sz") + code[2:]


def fetch_yahoo(code: str) -> pd.DataFrame:
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{yahoo_symbol(code)}?interval=1m&range=5d&includePrePost=false"
    )
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    payload = r.json()
    result = ((payload.get("chart") or {}).get("result") or [None])[0]
    if not result:
        raise RuntimeError("empty yahoo result")
    ts = result.get("timestamp") or []
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    rows = []
    for i, t in enumerate(ts):
        o = (quote.get("open") or [None])[i]
        h = (quote.get("high") or [None])[i]
        low = (quote.get("low") or [None])[i]
        c = (quote.get("close") or [None])[i]
        v = (quote.get("volume") or [None])[i]
        if c is None:
            continue
        dt = pd.Timestamp(t, unit="s", tz="UTC").tz_convert("Asia/Shanghai").tz_localize(None)
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "symbol": code,
                "open": float(o if o is not None else c),
                "high": float(h if h is not None else c),
                "low": float(low if low is not None else c),
                "close": float(c),
                "volume": float(v or 0),
                "factor": 1.0,
            }
        )
    if not rows:
        raise RuntimeError("no yahoo bars")
    return pd.DataFrame(rows)


def fetch_sina(code: str) -> pd.DataFrame:
    url = (
        "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData"
        f"?symbol={sina_symbol(code)}&scale=1&ma=no&datalen=1023"
    )
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    data = r.json()
    if not data:
        raise RuntimeError("empty sina result")
    rows = []
    for item in data:
        rows.append(
            {
                "date": item["day"],
                "symbol": code,
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
                "volume": float(item.get("volume") or 0),
                "factor": 1.0,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    codes = current_csi300()
    ok = []
    fail = {}
    sources = {}
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for i, code in enumerate(codes, 1):
        dest = OUT_DIR / f"{code.lower()}.csv"
        try:
            try:
                df = fetch_yahoo(code)
                src = "yahoo"
            except Exception:
                df = fetch_sina(code)
                src = "sina"
            df.to_csv(dest, index=False)
            ok.append(code)
            sources[src] = sources.get(src, 0) + 1
        except Exception as exc:
            fail[code] = f"{type(exc).__name__}: {exc}"
        if i % 25 == 0 or i == len(codes):
            print(f"progress {i}/{len(codes)} ok={len(ok)} fail={len(fail)}", flush=True)
        time.sleep(0.12)
    summary = {
        "started_at": started,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_target": len(codes),
        "n_ok": len(ok),
        "n_fail": len(fail),
        "sources": sources,
        "csv_dir": str(OUT_DIR),
        "fail_sample": dict(list(fail.items())[:12]),
    }
    STATE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
