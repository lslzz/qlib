"""Route 3 + capabilities #2/#6: multi-model ensemble (LGB/XGB/CatBoost/DoubleEnsemble/Linear/DNN)
with Alpha158 or Alpha360 handlers and AverageEnsemble publish.
"""

from __future__ import annotations

import gc
import importlib
import json
import os
import pickle
import shutil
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


def _normalize_score_matrix(mat: pd.DataFrame, norm: str) -> pd.DataFrame:
    """Cross-sectional per-day normalization on a [datetime x instrument] score matrix."""
    mode = (norm or "zscore").lower()
    if mode in {"zscore", "average_zscore"}:
        std = mat.std(axis=1, ddof=0).replace(0, np.nan)
        return mat.sub(mat.mean(axis=1), axis=0).div(std, axis=0)
    if mode == "clip_z":
        std = mat.std(axis=1, ddof=0).replace(0, np.nan)
        return mat.sub(mat.mean(axis=1), axis=0).div(std, axis=0).clip(-3.0, 3.0)
    if mode == "rank":
        return mat.rank(axis=1, pct=True) - 0.5
    if mode in {"rank_gauss", "valid_icir_rank_gauss"}:
        from scipy.stats import norm as sp_norm

        r = mat.rank(axis=1, pct=True).clip(0.002, 0.998)
        vals = sp_norm.ppf(r.to_numpy(dtype=float))
        return pd.DataFrame(vals, index=r.index, columns=r.columns)
    raise ValueError(f"unsupported ensemble norm: {norm}")


def combine_ensemble(
    pred_map: dict[str, pd.DataFrame],
    *,
    weights: dict[str, float] | None = None,
    norm: str = "zscore",
    ema_span: int = 1,
) -> pd.DataFrame:
    """Vectorized cross-sectional ensemble blend with optional weights and causal EMA.

    ``norm``: ``zscore`` | ``clip_z`` | ``rank`` | ``rank_gauss``.
    ``ema_span``: causal per-instrument EWM span along datetime (1 = disabled; zero lookahead).
    """
    if not pred_map:
        raise ValueError("empty pred_map")
    names = [n for n in pred_map if weights is None or n in weights]
    if not names:
        names = list(pred_map.keys())
        weights = None

    if weights is None:
        w_map = {n: 1.0 / len(names) for n in names}
    else:
        raw = {n: max(float(weights.get(n, 0.0)), 0.0) for n in names}
        s = sum(raw.values())
        w_map = {n: (v / s if s > 0 else 1.0 / len(names)) for n, v in raw.items()}

    sample = pred_map[names[0]]
    is_mi = isinstance(sample.index, pd.MultiIndex) and "datetime" in (sample.index.names or [])
    if not is_mi:
        frames = [pred_map[n]["score"].rename(n) for n in names]
        wide = pd.concat(frames, axis=1)
        z = (wide - wide.mean()) / wide.std(ddof=0).replace(0, np.nan)
        w = pd.Series(w_map)
        return z.mul(w, axis=1).sum(axis=1).to_frame(name="score").sort_index()

    acc: pd.DataFrame | None = None
    wsum: pd.DataFrame | None = None
    for n in names:
        wt = w_map[n]
        if wt <= 0:
            continue
        mat = pred_map[n]["score"].unstack(level="instrument").sort_index()
        nm = _normalize_score_matrix(mat, norm)
        vm = nm.notna().astype(float) * wt
        mf = nm.fillna(0.0) * wt
        if acc is None:
            acc = mf
            wsum = vm
        else:
            acc = acc.add(mf, fill_value=0.0)
            wsum = wsum.add(vm, fill_value=0.0)
    assert acc is not None and wsum is not None
    out_mat = acc.div(wsum.replace(0, np.nan))

    span = int(ema_span or 1)
    if span > 1:
        # Strictly causal per-instrument EMA along datetime (past & present only)
        # ewm carries the last value through NaN; an instrument without a blended
        # score today (left the pool, no valid member) must not inherit yesterday's.
        out_mat = out_mat.ewm(span=span, min_periods=1).mean().where(out_mat.notna())
        std = out_mat.std(axis=1, ddof=0).replace(0, np.nan)
        out_mat = out_mat.sub(out_mat.mean(axis=1), axis=0).div(std, axis=0)

    s = out_mat.stack().rename("score")
    s.index.names = ["datetime", "instrument"]
    return s.to_frame().sort_index()


def average_ensemble(
    pred_map: dict[str, pd.DataFrame],
    *,
    weights: dict[str, float] | None = None,
    norm: str = "zscore",
    ema_span: int = 1,
) -> pd.DataFrame:
    """qlib.model.ens.ensemble.AverageEnsemble equivalent (supports rank_gauss + weights + EMA)."""
    if not pred_map:
        raise ValueError("empty pred_map")
    if len(pred_map) == 1 and norm in {"zscore", "average_zscore"} and int(ema_span or 1) <= 1:
        return next(iter(pred_map.values())).copy()
    return combine_ensemble(pred_map, weights=weights, norm=norm, ema_span=ema_span)


def _ensemble_blend_params(cfg: dict[str, Any]) -> tuple[str, int, str, float, float, float]:
    ens_cfg = cfg.get("ensemble") or {}
    method = str(ens_cfg.get("method") or "average_zscore").lower()
    norm = str(ens_cfg.get("norm") or ("rank_gauss" if "rank_gauss" in method else "zscore")).lower()
    ema_span = int(ens_cfg.get("ema_span") or 1)
    weight_mode = str(
        ens_cfg.get("weight_mode") or ("valid_icir" if "valid_icir" in method else "equal")
    ).lower()
    temp = float(ens_cfg.get("weight_temperature") or 0.05)
    min_w = float(ens_cfg.get("min_model_weight") or 0.05)
    max_w = float(ens_cfg.get("max_model_weight") or 0.35)
    return norm, ema_span, weight_mode, temp, min_w, max_w


def compute_valid_icir_weights(
    cfg: dict[str, Any],
    dataset,
    valid_pred_map: dict[str, pd.DataFrame],
    *,
    temperature: float = 0.05,
    min_weight: float = 0.05,
    max_weight: float = 0.35,
    valid_segment: list[str] | tuple[str, str] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute strictly out-of-sample model weights from valid-segment eval-universe main-board ICIR.

    ``valid_segment``: the effective (label-truncated) valid window the dataset used.
    """
    names = list(valid_pred_map.keys())
    if not names:
        return {}, {}
    try:
        from qlib.data import D

        segs = cfg.get("segments") or {}
        v_start, v_end = valid_segment or segs.get("valid", ["2024-01-01", "2024-12-31"])
        eval_insts = D.instruments(cfg["market"]["instruments"])
        lbl = D.features(eval_insts, [cfg["label"]["expression"]], start_time=v_start, end_time=v_end)
        lbl.columns = ["score"]
        lbl = lbl.swaplevel().sort_index()
        lbl_mb = filter_pred_tradeable(lbl, cfg)["score"].unstack(level="instrument").sort_index()
    except Exception:
        try:
            y_df = dataset.prepare("valid", col_set="label", data_key="infer")
            y_s = y_df.iloc[:, 0] if isinstance(y_df, pd.DataFrame) else y_df
            lbl_df = y_s.rename("score").to_frame()
            lbl_mb = filter_pred_tradeable(lbl_df, cfg)["score"].unstack(level="instrument").sort_index()
        except Exception:
            eq = {n: 1.0 / len(names) for n in names}
            return eq, {}

    metrics: dict[str, dict[str, float]] = {}
    icirs: list[float] = []
    for n in names:
        mat = valid_pred_map[n]["score"].unstack(level="instrument").sort_index()
        cols = mat.columns.intersection(lbl_mb.columns)
        a = mat[cols]
        b = lbl_mb.reindex(a.index)[cols]
        keep = (a.notna() & b.notna()).sum(axis=1) >= 20
        a, b = a[keep], b[keep]
        if len(a) < 10:
            metrics[n] = {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0, "rank_icir": 0.0, "n_days": int(len(a))}
            icirs.append(0.0)
            continue
        am = a.where(b.notna())
        bm = b.where(a.notna())
        ac = am.sub(am.mean(axis=1), axis=0)
        bc = bm.sub(bm.mean(axis=1), axis=0)
        denom = np.sqrt((ac**2).sum(axis=1) * (bc**2).sum(axis=1)).replace(0, np.nan)
        ic_s = ((ac * bc).sum(axis=1) / denom).dropna()
        ar = am.rank(axis=1)
        br = bm.rank(axis=1)
        arc = ar.sub(ar.mean(axis=1), axis=0)
        brc = br.sub(br.mean(axis=1), axis=0)
        rdenom = np.sqrt((arc**2).sum(axis=1) * (brc**2).sum(axis=1)).replace(0, np.nan)
        ric_s = ((arc * brc).sum(axis=1) / rdenom).dropna()

        ic_m = float(ic_s.mean()) if len(ic_s) else 0.0
        ic_sd = float(ic_s.std()) if len(ic_s) > 1 else 0.0
        icir = ic_m / ic_sd if ic_sd > 1e-12 else 0.0
        ric_m = float(ric_s.mean()) if len(ric_s) else 0.0
        ric_sd = float(ric_s.std()) if len(ric_s) > 1 else 0.0
        ricir = ric_m / ric_sd if ric_sd > 1e-12 else 0.0
        metrics[n] = {
            "ic": round(ic_m, 6),
            "icir": round(icir, 6),
            "rank_ic": round(ric_m, 6),
            "rank_icir": round(ricir, 6),
            "n_days": int(len(ic_s)),
        }
        icirs.append(max(icir, 0.0))

    arr = np.array(icirs, dtype=float)
    if float(arr.sum()) <= 1e-12:
        eq = {n: 1.0 / len(names) for n in names}
        return eq, metrics
    t = max(float(temperature), 1e-4)
    z = (arr - np.max(arr)) / t
    e = np.exp(z)
    w = e / e.sum()
    lo = float(min_weight) if (min_weight > 0 and min_weight * len(names) < 1.0) else 0.0
    hi = float(max_weight) if (max_weight > 0 and max_weight * len(names) > 1.0) else 1.0
    if lo > 0.0 or hi < 1.0:
        for _ in range(12):
            w = np.clip(w, lo, hi)
            w = w / w.sum()
    return {n: round(float(v), 6) for n, v in zip(names, w)}, metrics


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_pickle(path: Path, obj: Any) -> None:
    _atomic_write_bytes(path, pickle.dumps(obj))


def _atomic_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _model_staging_dir(signal_dir: Path, kind: str) -> Path:
    from app.services.production.scratch import _pid_alive

    root = signal_dir / ".staging"
    if root.is_dir():
        for d in root.iterdir():
            try:
                pid = int(d.name.rsplit("_", 1)[-1])
            except ValueError:
                continue
            if d.is_dir() and pid != os.getpid() and not _pid_alive(pid):
                shutil.rmtree(d, ignore_errors=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    p = root / f"models_{kind.lower()}_{stamp}_{os.getpid()}"
    p.mkdir(parents=True, exist_ok=False)
    return p


def _promote_model_dir(staging: Path, final: Path, *, replace_all: bool) -> Path | None:
    """Move trained models from ``staging`` into ``final``; return the backup dir.

    With ``replace_all`` the previous ``final`` is kept as one backup under
    ``<signal_dir>/.model_backups`` so a bad publish can be rolled back by hand.
    Otherwise only the retrained ``*.pkl`` files replace their namesakes.
    """
    from app.services.production.fitted_state import MANIFEST

    final.parent.mkdir(parents=True, exist_ok=True)
    if not replace_all:
        final.mkdir(parents=True, exist_ok=True)
        files = [p for p in staging.iterdir() if p.is_file()]
        for p in sorted(files, key=lambda p: p.name == MANIFEST):
            os.replace(p, final / p.name)
        shutil.rmtree(staging, ignore_errors=True)
        return None
    backup_root = staging.parent.parent / ".model_backups"
    backup_root.mkdir(parents=True, exist_ok=True)
    backup = backup_root / final.relative_to(staging.parent.parent).as_posix().replace("/", "__")
    if backup.exists():
        shutil.rmtree(backup)
    if final.exists():
        os.replace(final, backup)
    os.replace(staging, final)
    return backup if backup.exists() else None


def _merge_plan(
    final: Path,
    dataset: Any,
    built: dict[str, Any],
    label: dict[str, Any],
    *,
    partial: bool,
    publish: bool,
    ensemble: dict[str, Any],
) -> tuple[bool, dict[str, dict[str, Any]] | None, dict[str, Any]]:
    """Decide how a training run lands in ``final``: (replace_all, carried members, ensemble).

    A partial run may only keep previous members that share label, segments and
    fitted state; otherwise a challenger dir is replaced whole and a live publish
    is refused, so one directory never mixes incompatible members.
    """
    from app.services.production import fitted_state as fs

    if not partial or not final.exists() or not any(final.glob("*.pkl")):
        return True, None, ensemble
    try:
        prev = fs.read_manifest(final)
    except fs.FittedStateError:
        prev = None
    compatible = bool(
        prev
        and prev.get("fitted_fingerprint") == fs.fitted_fingerprint(dataset)
        and (prev.get("label") or {}).get("expression") == label.get("expression")
        and prev.get("segments") == built.get("segments")
    )
    if compatible:
        assert prev is not None
        return False, dict(prev.get("members") or {}), dict(prev.get("ensemble") or ensemble)
    if publish:
        raise RuntimeError(
            "refuse partial publish: live models were trained under a different label, "
            "segments or fitted state; run a full train instead"
        )
    return True, None, ensemble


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
    signal_dir = Path(cfg["paths"]["signal_dir"])
    final_model_dir = signal_dir / ("models" if publish else f"models_challenger/{kind.lower()}")
    model_dir = _model_staging_dir(signal_dir, kind)
    try:
        meta = _train_into_staging(
            cfg,
            R=R,
            built=built,
            kind=kind,
            applied=applied,
            want=want,
            publish=publish,
            model_dir=model_dir,
            final_model_dir=final_model_dir,
        )
    finally:
        if model_dir.exists():
            shutil.rmtree(model_dir, ignore_errors=True)
    return meta


def _train_into_staging(
    cfg: dict[str, Any],
    *,
    R: Any,
    built: dict[str, Any],
    kind: str,
    applied: dict[str, Any] | None,
    want: set[str] | None,
    publish: bool,
    model_dir: Path,
    final_model_dir: Path,
) -> dict[str, Any]:
    from app.services.production import fitted_state as fs

    dataset = built["dataset"]
    end = built["end"]
    schema = fs.feature_schema(dataset.handler)
    pred_map: dict[str, pd.DataFrame] = {}
    valid_pred_map: dict[str, pd.DataFrame] = {}
    member_features: dict[str, int | None] = {}
    trained: list[str] = []
    skipped: list[str] = []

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
                pred = predict_to_frame(model, dataset, segment="test")
                try:
                    valid_pred_map[spec["name"]] = predict_to_frame(model, dataset, segment="valid")
                except Exception:
                    pass
            except Exception as e:
                skipped.append(f"{spec['name']}:fit_error:{e}")
                continue
            member_features[spec["name"]] = fs.check_member_schema(spec["name"], model, schema)
            pred_map[spec["name"]] = pred
            trained.append(spec["name"])
            with (model_dir / f"{spec['name']}.pkl").open("wb") as mf:
                pickle.dump(model, mf)
            R.save_objects(**{f"pred_{spec['name']}.pkl": pred})
            # Release fitted tree/model buffers before fitting the next model to cut peak RAM
            del model
            gc.collect()

        if not trained:
            raise RuntimeError(f"no model trained; live models left untouched: {skipped}")
        fit_errors = [s for s in skipped if ":fit_error:" in s]
        if publish and fit_errors:
            raise RuntimeError(
                f"refuse to publish a partial ensemble; live models left untouched: {fit_errors}"
            )

        norm, ema_span, weight_mode, w_temp, min_w, max_w = _ensemble_blend_params(cfg)
        ens_weights: dict[str, float] | None = None
        valid_metrics: dict[str, dict[str, float]] = {}
        if weight_mode == "valid_icir" and len(valid_pred_map) >= 2:
            ens_weights, valid_metrics = compute_valid_icir_weights(
                cfg,
                dataset,
                valid_pred_map,
                temperature=w_temp,
                min_weight=min_w,
                max_weight=max_w,
                valid_segment=(built.get("segments") or {}).get("valid"),
            )
        ens = combine_ensemble(pred_map, weights=ens_weights, norm=norm, ema_span=ema_span)
        ens_tradeable = filter_pred_tradeable(ens, cfg)
        R.save_objects(**{"pred.pkl": ens, "pred_tradeable.pkl": ens_tradeable})
        recorder = R.get_recorder()
        try:
            run_id = recorder.id
        except Exception:
            run_id = None

    ensemble = {"norm": norm, "ema_span": ema_span, "weight_mode": weight_mode, "weights": ens_weights}
    replace_all, carried, ensemble = _merge_plan(
        final_model_dir, dataset, built, cfg["label"], partial=want is not None, publish=publish, ensemble=ensemble
    )
    manifest = fs.write_manifest(
        model_dir,
        dataset=dataset,
        member_features=member_features,
        kind=kind,
        built=built,
        label=cfg["label"],
        ensemble=ensemble,
        run_id=run_id,
        carried=carried,
    )

    out = signal_pred_path(cfg)
    tag = kind.lower().replace("alpha", "a")
    _atomic_pickle(out.parent / f"pred_{tag}.pkl", ens)
    backup = _promote_model_dir(model_dir, final_model_dir, replace_all=replace_all)
    if publish:
        _atomic_pickle(out, ens)
        _atomic_pickle(out.parent / "pred_tradeable.pkl", ens_tradeable)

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
        "segments": built.get("segments"),
        "time_contract": built.get("time_contract"),
        "publish": publish,
        "lgb_kwargs_applied": applied or None,
        "trained_models": trained,
        "skipped_models": skipped,
        "ensemble_method": cfg["ensemble"].get("method"),
        "ensemble_norm": norm,
        "ensemble_ema_span": ema_span,
        "ensemble_weight_mode": weight_mode,
        "ensemble_weights": ens_weights,
        "valid_model_metrics": valid_metrics or None,
        "experiment_name": exp_name,
        "run_id": run_id,
        "n_rows": int(len(ens)),
        "n_tradeable_rows": int(len(ens_tradeable)),
        "signal_path": str(out),
        "model_dir": str(final_model_dir),
        "model_backup_dir": str(backup) if backup else None,
        "fitted_state": {
            "mode": "pinned",
            "fingerprint": manifest["fitted_fingerprint"],
            "feature_schema_sha256": manifest["feature_schema"]["sha256"],
            "members": sorted(manifest["members"]),
        },
    }
    # Stamp current train evidence even if process later overwrites signal meta elsewhere.
    meta["feature_dim_hint"] = (
        360
        if str(kind).lower() in {"alpha360", "360"}
        else 158 + len(meta["extra_features"])
    )
    text = json.dumps(meta, ensure_ascii=False, indent=2)
    if publish:
        _atomic_text(signal_meta_path(cfg), text)
        _atomic_text(Path(cfg["paths"]["state_dir"]) / "last_train.json", text)
    else:
        _atomic_text(Path(cfg["paths"]["state_dir"]) / f"last_train_{tag}.json", text)
    return meta


def alpha360_instruments(cfg: dict[str, Any]) -> str | None:
    """Alpha360 universe override; 360-dim CSI800 matrices exceed RAM on a 30GB CPU host."""
    a360 = (cfg.get("capabilities") or {}).get("alpha360") or {}
    inst = a360.get("instruments")
    return str(inst) if inst else None


def train_alpha360(cfg: dict[str, Any] | None = None, *, publish: bool = False) -> dict[str, Any]:
    """Explicit Alpha360 training entry (capability #2)."""
    cfg = cfg or load_pipeline_config()
    return train_and_publish(
        cfg,
        dataset_kind="Alpha360",
        publish=publish,
        instruments=alpha360_instruments(cfg),
    )
