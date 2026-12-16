"""Route 3 + capabilities #2/#6: multi-model ensemble (LGB/XGB/CatBoost/DoubleEnsemble/Linear/DNN)
with Alpha158 or Alpha360 handlers and AverageEnsemble publish.
"""

from __future__ import annotations

import importlib
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.production.common import ensure_qlib
from app.services.production.config import load_pipeline_config, signal_meta_path, signal_pred_path
from app.services.production.datasets import build_handler_dataset, predict_to_frame
from app.services.production.hyperparam import load_applied_lgb_kwargs
from app.services.production.universe import filter_pred_tradeable


def _model_available(module_path: str, class_name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(module_path)
        getattr(mod, class_name)
        if class_name == "XGBModel":
            import xgboost  # noqa: F401
        if class_name == "CatBoostModel":
            import catboost  # noqa: F401
        if class_name in {"DNNModelPytorch", "GRUModel", "LSTMModel", "ALSTMModel"}:
            import torch  # noqa: F401
        return True, ""
    except Exception as e:
        return False, str(e)


def average_ensemble(pred_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """qlib.model.ens.ensemble.AverageEnsemble equivalent (day zscore → mean)."""
    if not pred_map:
        raise ValueError("empty pred_map")
    if len(pred_map) == 1:
        return next(iter(pred_map.values())).copy()
    frames = []
    for name, df in pred_map.items():
        frames.append(df["score"].rename(name))
    wide = pd.concat(frames, axis=1)

    def _z(g: pd.DataFrame) -> pd.DataFrame:
        return (g - g.mean()) / (g.std(ddof=0).replace(0, np.nan))

    if isinstance(wide.index, pd.MultiIndex) and "datetime" in (wide.index.names or []):
        z = wide.groupby(level="datetime", group_keys=False).apply(_z)
    else:
        z = _z(wide)
    return z.mean(axis=1).to_frame(name="score").sort_index()


def train_and_publish(
    cfg: dict[str, Any] | None = None,
    *,
    dataset_kind: str | None = None,
    publish: bool = True,
    model_names: list[str] | None = None,
    instruments: str | None = None,
    label: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(cfg or load_pipeline_config())
    if label:
        cfg = {**cfg, "label": {**(cfg.get("label") or {}), **label}}
    caps = cfg.get("capabilities") or {}
    kind = dataset_kind or caps.get("dataset") or "Alpha158"
    applied = load_applied_lgb_kwargs(cfg)
    want = {n.lower() for n in model_names} if model_names else None

    from qlib.workflow import R

    ensure_qlib(cfg)
    built = build_handler_dataset(cfg, dataset_kind=kind, instruments=instruments)
    dataset = built["dataset"]
    end = built["end"]

    pred_map: dict[str, pd.DataFrame] = {}
    trained: list[str] = []
    skipped: list[str] = []
    signal_dir = Path(cfg["paths"]["signal_dir"])
    model_dir = signal_dir / ("models" if publish else f"models_challenger/{kind.lower()}")
    model_dir.mkdir(parents=True, exist_ok=True)

    exp_name = cfg["ensemble"]["experiment_name"]
    with R.start(experiment_name=exp_name):
        for spec in cfg["ensemble"]["models"]:
            if want is not None and spec["name"].lower() not in want:
                skipped.append(f"{spec['name']}:not_selected")
                continue
            if not spec.get("enabled", True):
                skipped.append(f"{spec['name']}:disabled")
                continue
            ok, reason = _model_available(spec["module_path"], spec["class"])
            if not ok:
                skipped.append(f"{spec['name']}:unavailable:{reason}")
                continue
            mod = importlib.import_module(spec["module_path"])
            cls = getattr(mod, spec["class"])
            kwargs = dict(spec.get("kwargs") or {})
            if spec["name"] == "lightgbm" and applied:
                kwargs.update(applied)
                kwargs.setdefault("loss", "mse")
            # DNN input dim must match handler feature width (Alpha158 / Promoted / 360)
            if spec["class"] == "DNNModelPytorch":
                pt = dict(kwargs.get("pt_model_kwargs") or {})
                if kind.lower() in {"alpha360", "360"}:
                    pt["input_dim"] = 360
                else:
                    try:
                        feat_df = dataset.prepare("train", col_set="feature", data_key="infer")
                        pt["input_dim"] = int(feat_df.shape[1])
                    except Exception:
                        pt["input_dim"] = 158 + len(built.get("extra_features") or [])
                kwargs["pt_model_kwargs"] = pt
                kwargs.setdefault("GPU", -1)
                # torch>=2.6 defaults weights_only=True; qlib checkpoint load needs False
                import os
                import tempfile

                import torch

                _orig_load = torch.load

                def _torch_load(*args, **kw):
                    kw.setdefault("weights_only", False)
                    return _orig_load(*args, **kw)

                torch.load = _torch_load  # type: ignore[assignment]
            try:
                model = cls(**kwargs)
                if spec["class"] == "DNNModelPytorch":
                    # Pre-seed checkpoint so restore never hits an empty tempfile when
                    # valid loss never beats +inf (NaN path) under newer torch.
                    fd, ckpt = tempfile.mkstemp(suffix=".pt")
                    os.close(fd)
                    torch.save(model.dnn_model.state_dict(), ckpt)
                    try:
                        model.fit(dataset, save_path=ckpt)
                    finally:
                        try:
                            os.remove(ckpt)
                        except OSError:
                            pass
                else:
                    model.fit(dataset)
                pred = predict_to_frame(model, dataset)
            except Exception as e:
                skipped.append(f"{spec['name']}:fit_error:{e}")
                continue
            pred_map[spec["name"]] = pred
            trained.append(spec["name"])
            with (model_dir / f"{spec['name']}.pkl").open("wb") as mf:
                pickle.dump(model, mf)
            R.save_objects(**{f"pred_{spec['name']}.pkl": pred})

        ens = average_ensemble(pred_map)
        ens_tradeable = filter_pred_tradeable(ens, cfg)
        R.save_objects(**{"pred.pkl": ens, "pred_tradeable.pkl": ens_tradeable})
        recorder = R.get_recorder()
        try:
            run_id = recorder.id
        except Exception:
            run_id = None

    out = signal_pred_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    tag = kind.lower().replace("alpha", "a")
    with (out.parent / f"pred_{tag}.pkl").open("wb") as f:
        pickle.dump(ens, f)
    if publish:
        with out.open("wb") as f:
            pickle.dump(ens, f)
        with (out.parent / "pred_tradeable.pkl").open("wb") as f:
            pickle.dump(ens_tradeable, f)

    asof = None
    if isinstance(ens.index, pd.MultiIndex):
        asof = str(pd.Timestamp(ens.index.get_level_values("datetime").max()).date())

    meta = {
        "published_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "asof": asof,
        "calendar_end": end,
        "dataset": kind,
        "handler_class": built.get("handler_class"),
        "extra_features": built.get("extra_features") or [],
        "instruments": built.get("instruments"),
        "label": cfg["label"],
        "publish": publish,
        "lgb_kwargs_applied": applied or None,
        "trained_models": trained,
        "skipped_models": skipped,
        "ensemble_method": cfg["ensemble"].get("method"),
        "experiment_name": exp_name,
        "run_id": run_id,
        "n_rows": int(len(ens)),
        "n_tradeable_rows": int(len(ens_tradeable)),
        "signal_path": str(out),
    }
    # Stamp current train evidence even if process later overwrites signal meta elsewhere.
    meta["feature_dim_hint"] = (
        360
        if str(kind).lower() in {"alpha360", "360"}
        else 158 + len(meta["extra_features"])
    )
    if publish:
        signal_meta_path(cfg).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        state = Path(cfg["paths"]["state_dir"]) / "last_train.json"
        state.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        state = Path(cfg["paths"]["state_dir"]) / f"last_train_{tag}.json"
        state.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def train_alpha360(cfg: dict[str, Any] | None = None, *, publish: bool = True) -> dict[str, Any]:
    """Explicit Alpha360 training entry (capability #2)."""
    return train_and_publish(cfg, dataset_kind="Alpha360", publish=publish)
