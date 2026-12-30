"""Route 2/6: tradeable universe helpers (main-board only by default)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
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


def scope_pool(cfg: dict[str, Any]) -> str | None:
    return scopes(cfg)["execution_pool"]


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
    inst = df.index.get_level_values("instrument")
    allowed = {i for i in inst.unique() if is_tradeable(i, cfg)}
    return df.loc[inst.isin(allowed)]


SCOPE_PROTOCOL = "execution_scope_v1"


def scopes(cfg: dict[str, Any]) -> dict[str, Any]:
    """Separate identities for training, label retrieval, execution and the performance benchmark."""
    m = cfg.get("market") or {}
    train = m.get("train_instruments") or m.get("instruments")
    execution = m.get("execution_instruments") or train
    return {"train_pool": train, "label_pool": execution, "execution_pool": execution,
            "diagnostic_pool": m.get("instruments"), "benchmark": m.get("benchmark"),
            "boards": list(m.get("tradeable_boards") or ["主板"]),
            "exclude_prefixes": [str(p) for p in m.get("exclude_prefixes") or []]}


class ExecutionScope:
    """Point-in-time membership of the execution pool, read from the pool's own spans."""

    def __init__(self, pool: str | None, spans: dict[str, list[tuple[str, str]]], cfg: dict[str, Any],
                 *, tradeable_only: bool = True, reason: str | None = None):
        self.pool = pool
        self.spans = spans
        self.cfg = cfg
        self.tradeable_only = tradeable_only
        self.reason = reason
        self.last = max((e for v in spans.values() for _, e in v), default=None)
        rules = [str(p) for p in (cfg.get("market") or {}).get("exclude_prefixes") or []]
        body = hashlib.sha256(json.dumps([SCOPE_PROTOCOL, pool, tradeable_only, rules]).encode()).hexdigest()[:12]
        self.membership_digest = hashlib.sha256(json.dumps(sorted(spans.items())).encode()).hexdigest()[:12]
        self.scope_id = f"{pool}:{'main' if tradeable_only else 'all'}:{body}"
        self._cache: dict[tuple[str, bool], frozenset[str]] = {}
        self._ok = {c for c in spans if is_tradeable(c, cfg)}

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any], *, pool: str | None = None, tradeable_only: bool = True) -> "ExecutionScope":
        pool = pool or scopes(cfg)["execution_pool"]
        uri = (cfg.get("paths") or {}).get("provider_uri")
        if not pool:
            return cls(None, {}, cfg, tradeable_only=tradeable_only, reason="pool_unspecified")
        f = Path(str(uri or "")) / "instruments" / f"{pool}.txt"
        if not uri or not f.is_file():
            return cls(pool, {}, cfg, tradeable_only=tradeable_only, reason="membership_file_missing")
        spans: dict[str, list[tuple[str, str]]] = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) >= 3:
                spans.setdefault(p[0].upper(), []).append((p[1], p[2]))
        return cls(pool, spans, cfg, tradeable_only=tradeable_only, reason=None if spans else "membership_file_empty")

    @property
    def verified(self) -> bool:
        return self.reason is None

    def describe(self) -> dict[str, Any]:
        return {"protocol": SCOPE_PROTOCOL, "scope_id": self.scope_id, "pool": self.pool,
                "tradeable_only": self.tradeable_only, "membership": "verified" if self.verified else "unknown",
                "reason": self.reason, "membership_until": self.last, "membership_digest": self.membership_digest,
                "exclude_prefixes": scopes(self.cfg)["exclude_prefixes"]}

    def unknown_on(self, day: str) -> str | None:
        if not self.verified:
            return self.reason
        return "membership_expired" if self.last and day > self.last else None

    def members(self, day: str, *, tradeable_only: bool | None = None) -> frozenset[str]:
        only = self.tradeable_only if tradeable_only is None else tradeable_only
        key = (day, only)
        hit = self._cache.get(key)
        if hit is None:
            hit = frozenset(c for c, v in self.spans.items()
                            if (not only or c in self._ok) and any(s <= day <= e for s, e in v))
            self._cache[key] = hit
        return hit

    def restrict(self, frame: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        """Keep only rows whose instrument belongs to the scope on that session."""
        if frame.empty:
            return frame
        days = frame.index.get_level_values("datetime")
        inst = frame.index.get_level_values("instrument")
        mask = pd.Series(False, index=range(len(frame))).to_numpy().copy()
        codes, uniq = pd.factorize(days)
        order = codes.argsort(kind="stable")
        bounds = np.flatnonzero(np.diff(codes[order])) + 1
        inst_a = np.asarray(inst)
        for grp in np.split(order, bounds):
            allowed = self.members(str(pd.Timestamp(uniq[codes[grp[0]]]).date()))
            mask[grp] = np.fromiter((i in allowed for i in inst_a[grp]), dtype=bool, count=len(grp))
        return frame.loc[mask]

    def table(self, sessions) -> pd.MultiIndex:
        """``(session, instrument)`` eligibility built from membership spans only."""
        days = [str(d)[:10] for d in sessions]
        out, who = [], []
        for d in days:
            members = sorted(self.members(d))
            out += [d] * len(members)
            who += members
        return pd.MultiIndex.from_arrays([pd.DatetimeIndex(out), pd.Index(who, dtype=object)],
                                         names=["datetime", "instrument"])

    def spans_on(self, day: str, code: str) -> tuple[str, str] | None:
        return next(((s, e) for s, e in self.spans.get(code, ()) if s <= day <= e), None)
