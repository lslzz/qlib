#!/usr/bin/env python3
"""Read-only field-contract audit of the Qlib cn_data provider.

Never initialises Qlib and never writes into the provider. The JSON report goes
to ``--out`` (default ``storage/audits/cn_data_contract_<ts>.json``).

Examples:
  python scripts/audit_cn_data_contract.py --days 40 --baseline-end 2026-12-14
  python scripts/audit_cn_data_contract.py --provider /tmp/copy/cn_data --holdings SH600183
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.production.data_audit import DEFAULT_POOLS, audit_provider  # noqa: E402

PIPELINE_YAML = ROOT / "configs" / "production" / "pipeline.yaml"
RELEASE_TAG_FILE = Path("/data/ai/qlib/.qlib/update_state/last_release_tag")


def _default_provider() -> str:
    raw = yaml.safe_load(PIPELINE_YAML.read_text(encoding="utf-8")) or {}
    return str((raw.get("paths") or {})["provider_uri"])


def _default_baseline() -> str | None:
    if RELEASE_TAG_FILE.exists():
        tag = RELEASE_TAG_FILE.read_text(encoding="utf-8").strip()
        return tag or None
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default=None, help="provider dir (default: pipeline.yaml paths.provider_uri)")
    ap.add_argument("--days", type=int, default=40)
    ap.add_argument(
        "--baseline-end",
        default=None,
        help="last day considered a trusted full release (default: last_release_tag)",
    )
    ap.add_argument("--pools", nargs="*", default=list(DEFAULT_POOLS))
    ap.add_argument("--holdings", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--fail-on-flags", action="store_true", help="exit 2 when any day is flagged")
    ap.add_argument("--contract", default=None, help="frozen field contract to admit against")
    ap.add_argument("--calibrate", nargs=2, metavar=("START", "END"), help="measure a contract on this span")
    ap.add_argument("--impact-against", default=None, help="older provider to diff against")
    ap.add_argument("--since", default=None, help="first session for --impact-against")
    ap.add_argument("--holdings-verified", action="store_true",
                    help="treat an empty --holdings list as a checked, empty account")
    args = ap.parse_args()

    provider = args.provider or _default_provider()
    if args.contract or args.calibrate or args.impact_against:
        from app.services.production import data_audit as da
        from app.services.production.provider_version import content_version

        out = Path(args.out) if args.out else ROOT / "storage" / "audits" / f"cn_data_{datetime.now():%Y%m%d_%H%M%S}.json"
        for src in (provider, args.impact_against):
            if src and Path(src).resolve() in out.resolve().parents:
                print("refuse to write the report inside the provider directory", file=sys.stderr)
                return 1
        version = content_version(provider)
        if args.calibrate:
            body = da.calibrate_contract(provider, start=args.calibrate[0], end=args.calibrate[1], source=version,
                                         pools=("all", *args.pools))
        elif args.impact_against:
            cal = da.read_calendar(Path(provider))
            body = da.impact_table(args.impact_against, provider, start=args.since or cal[-min(len(cal), args.days)],
                                   end=cal[-1])
            body["new_version"] = version
            body["old_version"] = content_version(args.impact_against)
        else:
            body = da.contract_audit(provider, contract=da.load_contract(args.contract), days=args.days,
                                     pools=args.pools, holdings=args.holdings if args.holdings or args.holdings_verified else None,
                                     source=version)
            body["data_version"] = version
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"report: {out} status={body.get('status', 'ok')} data_version={version}")
        return 2 if body.get("status") == "blocked" else 0
    baseline_end = args.baseline_end or _default_baseline()
    report = audit_provider(
        provider,
        days=args.days,
        baseline_end=baseline_end,
        pools=args.pools,
        holdings=args.holdings,
    )
    report["generated_at"] = datetime.now().isoformat(timespec="seconds")
    out = Path(args.out) if args.out else ROOT / "storage" / "audits" / (
        f"cn_data_contract_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    provider_real = Path(provider).resolve()
    if provider_real in out.resolve().parents:
        print("refuse to write the report inside the provider directory", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"report: {out}")
    print(f"provider: {report.get('provider_realpath')} calendar_end={report.get('calendar_end')}")
    if not report.get("ok"):
        print(report.get("error"))
        return 1
    b = report["baseline"]
    print(
        f"baseline<= {b['end']} ({b['n_days']}d): amount_ratio={b['amount_ratio_median']} "
        f"vwap_dev={b['vwap_dev_median']} factor_eq1={b['factor_eq1_frac']}"
    )
    for r in report["days"]:
        pools = " ".join(f"{p}={c['present']}/{c['expected']}" for p, c in r["pools"].items())
        print(
            f"{r['day']} n={r['n_present']:>5} {pools} amt_ratio={r['amount_ratio_median']} "
            f"vwap_dev={r['vwap_dev_median']} f1={r['factor_eq1_frac']} "
            f"fchg={r['factor_change_frac']} cont={r['continuity_break_frac']} "
            f"amt_z={r['amt_turn_z_20_median']} flags={','.join(r['flags']) or '-'}"
        )
    print(f"flagged_days={report['flagged_days']}")
    if args.fail_on_flags and report["flagged_days"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
