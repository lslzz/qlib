#!/usr/bin/env python3
"""Patch cn_data with today's A-share bars (Tencent kline), for post-close runs
when chenditc/investment_data has not published the day yet.
"""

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

QLIB_ROOT = Path(os.environ.get("QLIB_ROOT") or "/data/ai/qlib")
CN_DATA = QLIB_ROOT / ".qlib" / "qlib_data" / "cn_data"
UA = "Mozilla/5.0 (compatible; QlibStudio/1.0)"


def _symbol_fname(code: str) -> str:
    c = code.strip().upper()
    if c.startswith(("SH", "SZ", "BJ")):
        return c.lower()
    digits = "".join(ch for ch in c if ch.isdigit())
    if digits.startswith(("5", "6", "9")):
        return f"sh{digits}"
    if digits.startswith(("4", "8")):
        return f"bj{digits}"
    return f"sz{digits}"


def _tx_symbol(code: str) -> str | None:
    fname = _symbol_fname(code)
    if fname.startswith(("sh", "sz")):
        return fname
    # BJ: tencent uses bj prefix on newer codes
    if fname.startswith("bj"):
        return fname
    return None


def active_instruments(asof_end: str) -> list[str]:
    path = CN_DATA / "instruments" / "all.txt"
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2] == asof_end:
            out.append(parts[0])
    return out


def fetch_day(code: str, day: str, timeout: float = 8.0) -> dict | None:
    sym = _tx_symbol(code)
    if not sym:
        return None
    # qfqday keeps continuity with adjusted series; volume unit ~手
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?" + urllib.parse.urlencode(
        {"param": f"{sym},day,,,8,qfq"}
    )
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://finance.qq.com/"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", "ignore"))
    except Exception:
        return None
    data = ((payload.get("data") or {}).get(sym)) or {}
    rows = data.get("qfqday") or data.get("day") or []
    for row in rows:
        if not row or str(row[0]) != day:
            continue
        try:
            open_ = float(row[1])
            close = float(row[2])
            high = float(row[3])
            low = float(row[4])
            volume = float(row[5])
        except Exception:
            return None
        # approximate amount: close * shares; volume is typically 手
        amount = close * volume * 100.0
        return {
            "symbol": sym,
            "date": day,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "amount": amount,
            "factor": 1.0,
            "change": 0.0,
            "adjclose": close,
            "vwap": close if volume <= 0 else amount / (volume * 100.0),
        }
    return None


def write_csv_dir(rows: list[dict], out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("*.csv"):
        p.unlink()
    fields = [
        "date",
        "symbol",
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
    ap.add_argument("--day", default="2026-12-08")
    ap.add_argument("--from-end", default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument(
        "--out",
        default=str(QLIB_ROOT / ".qlib" / "update_workdir" / "em_patch_csv"),
    )
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cal = (CN_DATA / "calendars" / "day.txt").read_text().strip().splitlines()
    cal_end = cal[-1].strip()
    from_end = args.from_end or cal_end
    if args.day <= cal_end:
        raise SystemExit(f"day {args.day} already in calendar (end={cal_end})")

    codes = active_instruments(from_end)
    # Prefer SH/SZ first; BJ support on tencent is uneven
    codes = [c for c in codes if c.upper().startswith(("SH", "SZ"))] + [
        c for c in codes if not c.upper().startswith(("SH", "SZ"))
    ]
    if args.limit > 0:
        codes = codes[: args.limit]
    print(f"fetch day={args.day} from_end={from_end} n={len(codes)} workers={args.workers}")

    rows: list[dict] = []
    fails = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fetch_day, code, args.day): code for code in codes}
        done = 0
        for fut in as_completed(futs):
            done += 1
            row = fut.result()
            if row:
                rows.append(row)
            else:
                fails += 1
            if done % 500 == 0 or done == len(futs):
                print(
                    f"  progress {done}/{len(futs)} ok={len(rows)} fail={fails} "
                    f"elapsed={time.time()-t0:.1f}s"
                )

    out_dir = Path(args.out)
    n = write_csv_dir(rows, out_dir)
    meta = {
        "day": args.day,
        "from_end": from_end,
        "requested": len(codes),
        "ok": n,
        "fail": fails,
        "out": str(out_dir),
        "source": "tencent_fqkline",
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))
    if n < max(100, int(0.3 * len(codes))):
        raise SystemExit(f"too few rows: {n}/{len(codes)}")


if __name__ == "__main__":
    main()
