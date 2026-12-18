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
    from app.services.production.factor_promote import load_extra_features, signal_meta_extra_names
    from app.services.production.handlers import Alpha158Promoted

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
    segs = cfg["segments"]
    handler_start = segs["train"][0]
    names = extra_names
    if names is None and align_signal_meta:
        names = signal_meta_extra_names(cfg)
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
        segments={
            "train": tuple(segs["train"]),
            "valid": tuple(segs["valid"]),
            "test": (segs["test_start"], end),
        },
    )
    return {
        "dataset": dataset,
        "handler_class": kind_name,
        "end": end,
        "instruments": market,
        "extra_features": [e["name"] for e in extras] if kind_name == "Alpha158Promoted" else [],
        "segments": {
            "train": list(segs["train"]),
            "valid": list(segs["valid"]),
            "test": [segs["test_start"], end],
        },
    }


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
