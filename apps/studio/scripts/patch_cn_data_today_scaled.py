#!/usr/bin/env python3
"""Append one trading day onto cn_data using Sina returns scaled to Qlib prices."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

QLIB_ROOT = Path(os.environ.get("QLIB_ROOT") or "/data/ai/qlib")
CN_DATA = Path(os.environ.get("QLIB_PATCH_CN_DATA") or QLIB_ROOT / ".qlib" / "qlib_data" / "cn_data")
UA = "Mozilla/5.0 (compatible; QlibStudio/1.0)"
FEATURE_FIELDS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "factor",
    "change",
    "adjclose",
    "vwap",
]


def _fname(code: str) -> str:
    c = code.strip().upper()
    if c.startswith(("SH", "SZ", "BJ")):
        return c.lower()
    digits = "".join(ch for ch in c if ch.isdigit())
    if digits.startswith(("5", "6", "9")):
        return f"sh{digits}"
    if digits.startswith(("4", "8")):
        return f"bj{digits}"
    return f"sz{digits}"


def _read_cal() -> list[str]:
    return (CN_DATA / "calendars" / "day.txt").read_text().strip().splitlines()


def _write_cal(days: list[str]) -> None:
    (CN_DATA / "calendars" / "day.txt").write_text("\n".join(days) + "\n", encoding="utf-8")


def _read_instruments() -> list[list[str]]:
    rows = []
    for line in (CN_DATA / "instruments" / "all.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            rows.append(parts[:3])
    return rows


def _write_instruments(rows: list[list[str]]) -> None:
    text = "\n".join(f"{a}\t{b}\t{c}" for a, b, c in rows) + "\n"
    (CN_DATA / "instruments" / "all.txt").write_text(text, encoding="utf-8")


def rollback_bad_day(day: str) -> dict:
    if CN_DATA.resolve().parent.name.endswith(".versions"):
        raise SystemExit("refuse to rewrite a sealed provider; stage a new version instead")
    cal = _read_cal()
    rows = _read_instruments()
    rolled = 0
    prev = cal[-2] if cal and cal[-1] == day else (cal[-1] if cal else None)
    for row in rows:
        code, start, end = row
        if end != day:
            continue
        fname = _fname(code)
        feat_dir = CN_DATA / "features" / fname
        if feat_dir.exists():
            for fp in feat_dir.glob("*.day.bin"):
                data = np.fromfile(fp, dtype="<f")
                if data.size == 0:
                    continue
                data[:-1].astype("<f").tofile(fp)
        if prev:
            row[2] = prev
        rolled += 1
    if cal and cal[-1] == day:
        _write_cal(cal[:-1])
    _write_instruments(rows)
    new_end = _read_cal()[-1]
    for name in ("csi300.txt", "csi500.txt", "csi800.txt", "csi1000.txt", "csiall.txt"):
        path = CN_DATA / "instruments" / name
        if not path.exists():
            continue
        out = []
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[2] == day:
                parts[2] = new_end
            out.append("\t".join(parts[:3]) if len(parts) >= 3 else line)
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return {"rolled_instruments": rolled, "calendar_end": new_end}


def fetch_sina_days(code: str, datalen: int = 30, timeout: float = 10.0) -> list[dict]:
    sym = _fname(code)
    if not sym.startswith(("sh", "sz")):
        return []
    url = (
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        "CN_MarketData.getKLineData?"
        + urllib.parse.urlencode({"symbol": sym, "scale": 240, "ma": 5, "datalen": datalen})
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "ignore")
            if not raw or raw[0] not in "[{":
                time.sleep(0.4 * (attempt + 1))
                continue
            arr = json.loads(raw)
            out = []
            for x in arr or []:
                out.append(
                    {
                        "day": x["day"],
                        "open": float(x["open"]),
                        "high": float(x["high"]),
                        "low": float(x["low"]),
                        "close": float(x["close"]),
                        "volume": float(x["volume"]),
                    }
                )
            return out
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return []


ANCHOR_FIELDS = ("close", "volume", "factor", "adjclose")


def qlib_value_on(code: str, field: str, cal_idx: int) -> float | None:
    """Finite positive bin value at exactly calendar index ``cal_idx``, else None."""
    path = CN_DATA / "features" / _fname(code) / f"{field}.day.bin"
    if not path.exists():
        return None
    arr = np.fromfile(path, dtype="<f")
    if arr.size < 2:
        return None
    pos = cal_idx - int(arr[0]) + 1
    if pos < 1 or pos >= arr.size:
        return None
    val = float(arr[pos])
    return val if np.isfinite(val) and val > 0 else None


def build_scaled_row(code: str, day: str, prev_day: str, prev_idx: int) -> dict | None:
    """Scale Sina OHLCV onto the Qlib adjusted basis anchored at ``prev_day``.

    Sina day bars carry no amount, so amount is NaN. VWAP stays ``close`` because
    the live Alpha158 ensemble has no infer-time Fillna (a NaN VWAP0 would blank
    the linear member for every stock); it is reported as an estimated field.
    ``factor`` and the ``adjclose/close`` ratio are carried from ``prev_day``,
    which matches the price scaling when there is no corporate action that day.
    """
    rows = fetch_sina_days(code)
    by_day = {r["day"]: r for r in rows}
    if day not in by_day or prev_day not in by_day:
        return None
    today = by_day[day]
    yest = by_day[prev_day]
    if yest["close"] <= 0 or yest["volume"] <= 0 or today["close"] <= 0:
        return None
    anchor = {f: qlib_value_on(code, f, prev_idx) for f in ANCHOR_FIELDS}
    if any(v is None for v in anchor.values()):
        return None
    scale = anchor["close"] / yest["close"]
    close = today["close"] * scale
    return {
        "symbol": _fname(code),
        "date": day,
        "open": today["open"] * scale,
        "high": today["high"] * scale,
        "low": today["low"] * scale,
        "close": close,
        "volume": anchor["volume"] * (today["volume"] / yest["volume"]),
        "amount": float("nan"),
        "factor": anchor["factor"],
        "change": today["close"] / yest["close"] - 1.0,
        "adjclose": close * (anchor["adjclose"] / anchor["close"]),
        "vwap": close,
    }


def active_codes(end: str) -> list[str]:
    out = []
    for a, b, c in _read_instruments():
        if c == end and a.upper().startswith(("SH", "SZ")):
            out.append(a)
    return out


def write_csv_dir(rows: list[dict], out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("*.csv"):
        p.unlink()
    fields = ["date", "symbol"] + FEATURE_FIELDS
    n = 0
    for row in rows:
        path = out_dir / f"{row['symbol']}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerow({k: row[k] for k in fields})
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--day",
        default=None,
        help="Trading day to append (YYYY-MM-DD). Default: next calendar day after cn_data end.",
    )
    ap.add_argument("--rollback-day", default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=str(QLIB_ROOT / ".qlib" / "update_workdir" / "scaled_patch_csv"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.rollback_day:
        info = rollback_bad_day(args.rollback_day)
        print("rollback", json.dumps(info, ensure_ascii=False), flush=True)

    cal = _read_cal()
    cal_end = cal[-1]
    if not args.day:
        # Default: assume next weekday after calendar end (A-share simple skip Sat/Sun).
        from datetime import datetime, timedelta

        d = datetime.strptime(cal_end, "%Y-%m-%d").date() + timedelta(days=1)
        while d.weekday() >= 5:
            d += timedelta(days=1)
        args.day = d.isoformat()
        print(f"auto --day={args.day} (calendar_end={cal_end})", flush=True)
    if args.day <= cal_end:
        raise SystemExit(f"day {args.day} already in calendar end={cal_end}; rollback first if needed")
    prev_day = cal_end
    prev_idx = len(cal) - 1
    codes = active_codes(prev_day)
    if args.limit:
        codes = codes[: args.limit]
    print(f"build scaled rows day={args.day} prev={prev_day} n={len(codes)} workers={args.workers}", flush=True)

    rows: list[dict] = []
    fails = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(build_scaled_row, code, args.day, prev_day, prev_idx): code for code in codes}
        done = 0
        for fut in as_completed(futs):
            done += 1
            row = fut.result()
            if row:
                rows.append(row)
            else:
                fails += 1
            if done % 200 == 0 or done == len(futs):
                print(
                    f"  progress {done}/{len(futs)} ok={len(rows)} fail={fails} "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    out_dir = Path(args.out)
    n = write_csv_dir(rows, out_dir)
    meta = {
        "day": args.day,
        "prev_day": prev_day,
        "requested": len(codes),
        "ok": n,
        "fail": fails,
        "out": str(out_dir),
        "coverage": n / len(codes) if codes else None,
        "source_day": args.day,
        "source": "sina_kline_scaled",
        "contract": "anchored_prev_day_v2",
        "missing_fields": ["amount"],
        "estimated_fields": ["vwap"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    if n < 800:
        raise SystemExit(f"too few scaled rows: {n}")


if __name__ == "__main__":
    main()
