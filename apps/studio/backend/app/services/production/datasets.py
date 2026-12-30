"""Alpha158 / Alpha360 dataset factory (capability #2)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def build_handler_dataset(
    cfg: dict[str, Any],
    end: str | None = None,
    *,
    dataset_kind: str | None = None,
    instruments: str | None = None,
    extra_names: list[str] | None = None,
    align_signal_meta: bool = False,
):
    """Build DatasetH with Alpha158 or Alpha360 + production RET label.

    ``extra_names``: restrict promoted extras to these names.
    ``align_signal_meta``: when True, pin extras to live signal meta so predict
    feature dim matches already-trained models (avoids 159 vs 160 mismatches).
    """
    from qlib.contrib.data.handler import Alpha158, Alpha360
    from qlib.data.dataset import DatasetH

    from app.services.production.common import calendar_end, ensure_qlib
    from app.services.production.factor_contract import validate_factor
    from app.services.production.factor_promote import load_extra_features, signal_meta_extra_names
    from app.services.production.handlers import Alpha158Promoted
    from app.services.production.time_contract import (
        label_future_offsets,
        provider_calendar,
        strict_segments,
    )

    ensure_qlib(cfg)
    end = end or calendar_end(cfg["paths"]["provider_uri"])
    caps = cfg.get("capabilities") or {}
    kind = (dataset_kind or caps.get("dataset") or "Alpha158").strip()
    market = (
        instruments
        or (cfg.get("market") or {}).get("train_instruments")
        or cfg["market"]["instruments"]
    )
    label_expr = cfg["label"]["expression"]
    label_name = cfg["label"].get("name") or "LABEL0"
    contract = strict_segments(
        provider_calendar(cfg["paths"]["provider_uri"]),
        {
            "train": cfg["segments"]["train"],
            "valid": cfg["segments"]["valid"],
            "test": (cfg["segments"]["test_start"], end),
        },
        max_future=label_future_offsets(label_expr)[1],
    )
    segs = contract["effective"]
    handler_start = segs["train"][0]
    names = extra_names
    if names is None and align_signal_meta:
        names = signal_meta_extra_names(cfg)
        if names is None:
            raise ValueError("cannot align legacy model features: signal meta has no extra_features list")
    extras = load_extra_features(cfg, names=names)
    if kind.lower() in {"alpha360", "360"}:
        cls = Alpha360
        kind_name = "Alpha360"
        handler = cls(
            instruments=market,
            start_time=handler_start,
            end_time=end,
            fit_start_time=segs["train"][0],
            fit_end_time=segs["train"][1],
            label=([label_expr], [label_name]),
        )
    elif extras:
        cls = Alpha158Promoted
        kind_name = "Alpha158Promoted"
        handler = cls(
            instruments=market,
            start_time=handler_start,
            end_time=end,
            fit_start_time=segs["train"][0],
            fit_end_time=segs["train"][1],
            label=([label_expr], [label_name]),
            extra_features=extras,
        )
    else:
        cls = Alpha158
        kind_name = "Alpha158"
        handler = cls(
            instruments=market,
            start_time=handler_start,
            end_time=end,
            fit_start_time=segs["train"][0],
            fit_end_time=segs["train"][1],
            label=([label_expr], [label_name]),
        )
    dataset = DatasetH(
        handler=handler,
        segments={k: tuple(v) for k, v in segs.items()},
    )
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    fit_end = segs["valid"][1]
    cutoff = cal[min(len(cal) - 1, cal.index(fit_end) + contract["max_future_sessions"])]
    return {
        "dataset": dataset,
        "model_data_cutoff": cutoff,
        "handler_class": kind_name,
        "end": end,
        "instruments": market,
        "extra_features": [e["name"] for e in extras] if kind_name == "Alpha158Promoted" else [],
        "extra_feature_ids": {e["name"]: validate_factor(e["expression"]).factor_id for e in extras}
        if kind_name == "Alpha158Promoted" else {},
        "extra_feature_exprs": {e["name"]: e["expression"] for e in extras} if kind_name == "Alpha158Promoted" else {},
        "segments": {k: list(v) for k, v in segs.items()},
        "time_contract": {k: v for k, v in contract.items() if k != "effective"},
        "task_manifest": _manifest(cfg, cal, segs, label_expr, kind_name, market, extras),
    }


def _manifest(cfg, cal, segs, label_expr, kind_name, market, extras) -> dict[str, Any]:
    from app.services.production.publication import data_version
    from app.services.production.time_contract import task_manifest
    from app.services.production.universe import scopes

    task = {"dataset": {"kwargs": {"segments": {k: tuple(v) for k, v in segs.items()},
                                   "handler": {"kwargs": {"fit_end_time": segs["train"][1]}}}}}
    return task_manifest(cal, [task], label=label_expr, identity={
        "data_version": data_version(cfg), "handler": kind_name, "instruments": str(market), "scopes": scopes(cfg),
        "extra_features": [[e["name"], e["expression"]] for e in extras] if kind_name == "Alpha158Promoted" else []})


def predict_to_frame(model, dataset, segment: str = "test") -> pd.DataFrame:
    try:
        pred = model.predict(dataset, segment=segment)
    except TypeError:
        if segment != "test":
            raise
        pred = model.predict(dataset)
    if isinstance(pred, pd.Series):
        return pred.to_frame(name="score")
    if isinstance(pred, pd.DataFrame):
        if "score" not in pred.columns:
            num = pred.select_dtypes("number").columns
            pred = pred.rename(columns={num[0]: "score"})
        return pred[["score"]]
    raise TypeError(f"unsupported pred type: {type(pred)}")
