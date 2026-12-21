"""Capability #8: dynamic benchmarks — Rolling baseline + DDG-DA."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from app.services.production.common import calendar_end, dump_json, ensure_qlib, report_subdir, state_path
from app.services.production.config import load_pipeline_config


def harvest_rolling_pred(cfg: dict[str, Any], exp_name: str, *, dest_name: str) -> dict[str, Any]:
    """Copy Rolling/DDG-DA combined pred.pkl into the production signal dir as a challenger."""
    import pickle

    from qlib.workflow import R

    dest = Path(cfg["paths"]["signal_dir"]) / dest_name
    try:
        rec = R.get_recorder(experiment_name=exp_name, recorder_name=None)
        pred = rec.load_object("pred.pkl")
    except Exception as e:
        return {"ok": False, "error": str(e), "exp_name": exp_name}
    if isinstance(pred, pd.Series):
        pred = pred.to_frame(name="score")
    elif hasattr(pred, "to_frame") and not hasattr(pred, "columns"):
        pred = pred.to_frame(name="score")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        pickle.dump(pred, f)
    return {"ok": True, "exp_name": exp_name, "path": str(dest), "n_rows": int(len(pred))}


def bench_market(cfg: dict[str, Any]) -> str:
    """Universe shared by Rolling and DDG-DA so their comparison stays like-for-like."""
    caps = cfg.get("capabilities", {}).get("dynamic_bench") or {}
    market = cfg.get("market") or {}
    return str(caps.get("instruments") or market.get("train_instruments") or market["instruments"])


def _write_rolling_conf(cfg: dict[str, Any], end: str, *, model: str = "linear") -> Path:
    """Materialize a rolling workflow yaml under production state."""
    caps = cfg.get("capabilities", {}).get("dynamic_bench") or {}
    segs = caps.get("segments") or {
        "train": ["2018-01-01", "2022-12-31"],
        "valid": ["2023-01-01", "2023-12-31"],
        "test": ["2024-01-01", end],
    }
    market = bench_market(cfg)
    benchmark = cfg["market"]["benchmark"]
    label_expr = cfg["label"]["expression"]
    label_name = cfg["label"].get("name") or "LABEL0"
    handler_start = segs["train"][0]
    test = list(segs["test"]) if isinstance(segs["test"], (list, tuple)) else [segs["test"], end]
    # Only auto-fill missing test end; keep explicit end dates (DDG-DA may shorten)
    if len(test) == 1:
        test = [test[0], end]
    elif len(test) >= 2 and (not test[1] or test[1] in {"null", "None", "auto"}):
        test = [test[0], end]
    else:
        test = [test[0], test[1]]
    # handler end_time should cover the configured test end (not always calendar last)
    handler_end = max(str(end), str(test[1]))

    if model == "lgb":
        from app.services.production.hyperparam import load_applied_lgb_kwargs

        lgb_kwargs = {
            "loss": "mse",
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 64,
            "num_threads": 8,
            "lambda_l1": 10,
            "lambda_l2": 10,
        }
        lgb_kwargs.update(load_applied_lgb_kwargs(cfg))
        model_block = {
            "class": "LGBModel",
            "module_path": "qlib.contrib.model.gbdt",
            "kwargs": lgb_kwargs,
        }
    else:
        model_block = {
            "class": "LinearModel",
            "module_path": "qlib.contrib.model.linear",
            "kwargs": {"estimator": "ridge", "alpha": 0.05},
        }

    conf = {
        "qlib_init": {"provider_uri": cfg["paths"]["provider_uri"], "region": "cn"},
        "market": market,
        "benchmark": benchmark,
        "data_handler_config": {
            "start_time": handler_start,
            "end_time": handler_end,
            "fit_start_time": segs["train"][0],
            "fit_end_time": segs["train"][1],
            "instruments": market,
            "label": ([label_expr], [label_name]),
        },
        "port_analysis_config": {
            "strategy": {
                "class": "TopkDropoutStrategy",
                "module_path": "qlib.contrib.strategy",
                "kwargs": {"signal": "<PRED>", "topk": 30, "n_drop": 5},
            },
            "backtest": {
                "start_time": test[0],
                "end_time": test[1],
                "account": 100000000,
                "benchmark": benchmark,
                "exchange_kwargs": {
                    "limit_threshold": 0.095,
                    "deal_price": "close",
                    "open_cost": 0.0005,
                    "close_cost": 0.0015,
                    "min_cost": 5,
                },
            },
        },
        "task": {
            "model": model_block,
            "dataset": {
                "class": "DatasetH",
                "module_path": "qlib.data.dataset",
                "kwargs": {
                    "handler": {
                        "class": "Alpha158",
                        "module_path": "qlib.contrib.data.handler",
                        "kwargs": {
                            "start_time": handler_start,
                            "end_time": handler_end,
                            "fit_start_time": segs["train"][0],
                            "fit_end_time": segs["train"][1],
                            "instruments": market,
                            "label": ([label_expr], [label_name]),
                        },
                    },
                    "segments": {
                        "train": segs["train"],
                        "valid": segs["valid"],
                        "test": test,
                    },
                },
            },
        },
    }
    out = Path(cfg["paths"]["state_dir"]) / f"rolling_conf_{model}.yaml"
    out.write_text(yaml.safe_dump(conf, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out


class _StudioRolling:
    """Rolling without handler-cache pickle (restricted unpickler blocks Alpha158)."""

    @staticmethod
    def make(base_cls, **kwargs):
        class _R(base_cls):  # type: ignore[misc,valid-type]
            def basic_task(self, enable_handler_cache=False):
                return super().basic_task(enable_handler_cache=False)

        return _R(**kwargs)


def run_rolling_baseline(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Offline Rolling (qlib.contrib.rolling.base.Rolling) — dynamic baseline."""
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.contrib.rolling.base import Rolling

    caps = cfg.get("capabilities", {}).get("dynamic_bench") or {}
    end = calendar_end(cfg["paths"]["provider_uri"])
    model = (caps.get("rolling_model") or "linear").lower()
    conf_path = _write_rolling_conf(cfg, end, model=model)
    step = int(caps.get("rolling_step") or 40)
    horizon = int(caps.get("horizon") or cfg["label"].get("horizon_days") or 5)
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    exp_name = caps.get("rolling_exp_name") or f"studio_rolling_baseline_{stamp}"
    # unique task-exp name avoids ExpAlreadyExistError from mlflow .trash
    rolling_exp = caps.get("rolling_task_exp") or f"{exp_name}_tasks"

    runner = _StudioRolling.make(
        Rolling,
        conf_path=conf_path,
        exp_name=exp_name,
        horizon=horizon,
        step=step,
        rolling_exp=rolling_exp,
    )
    runner.run()
    harvested = harvest_rolling_pred(cfg, exp_name, dest_name="pred_rolling_lgb.pkl")
    out_dir = report_subdir(cfg, "dynamic_bench")
    result = {
        "ok": True,
        "mode": "rolling_baseline",
        "market": bench_market(cfg),
        "conf_path": str(conf_path),
        "exp_name": exp_name,
        "harvested": harvested,
        "rolling_exp": rolling_exp,
        "step": step,
        "horizon": horizon,
        "model": model,
        "calendar_end": end,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(out_dir / "rolling_baseline.json", result)
    dump_json(state_path(cfg, "last_rolling_baseline.json"), result)
    return result


def ddgda_working_dir(cfg: dict[str, Any], step: int) -> Path:
    """Resume preference: 1) matching-step internal_data  2) proxy handler  3) fresh dir.

    Dirs are keyed by universe; a cached CSI800 proxy must never feed a CSI300 run.
    """
    caps = cfg.get("capabilities", {}).get("dynamic_bench") or {}
    state_root = Path(cfg["paths"]["state_dir"])
    prefix = f"ddgda_{bench_market(cfg)}_s{step}_"
    fresh = state_root / f"{prefix}{datetime.now().strftime('%Y%m%d%H%M%S')}"
    if caps.get("ddgda_working_dir"):
        working_dir = Path(caps["ddgda_working_dir"])
    elif caps.get("ddgda_force_fresh") is True:
        working_dir = fresh
    else:
        dirs = sorted(state_root.glob(f"{prefix}*"), key=lambda p: p.stat().st_mtime, reverse=True)
        by_internal = [p for p in dirs if (p / f"internal_data_s{step}.pkl").exists()]
        by_proxy = [p for p in dirs if (p / "handler_proxy.pkl").exists()]
        working_dir = (by_internal or by_proxy or [fresh])[0]
    working_dir.mkdir(parents=True, exist_ok=True)
    return working_dir


def run_ddgda(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """DDG-DA rolling meta-model (qlib.contrib.rolling.ddgda.DDGDA)."""
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.contrib.rolling.ddgda import DDGDA

    caps = cfg.get("capabilities", {}).get("dynamic_bench") or {}
    end = calendar_end(cfg["paths"]["provider_uri"])
    # Official-style long window — DDG-DA meta needs deep history (not the short production cuts)
    ddgda_cfg = dict(cfg)
    ddgda_cfg = {
        **cfg,
        "capabilities": {
            **(cfg.get("capabilities") or {}),
            "dynamic_bench": {
                **caps,
                "segments": caps.get("ddgda_segments")
                or {
                    "train": ["2008-01-01", "2016-12-31"],
                    "valid": ["2017-01-01", "2018-12-31"],
                    "test": ["2019-01-01", end],
                },
            },
        },
    }
    conf_path = _write_rolling_conf(ddgda_cfg, end, model=caps.get("ddgda_model") or "linear")
    # rewrite conf file name for clarity
    ddgda_model = str(caps.get("ddgda_model") or "linear")
    ddgda_conf = Path(cfg["paths"]["state_dir"]) / f"rolling_conf_ddgda_{ddgda_model}.yaml"
    ddgda_conf.write_text(conf_path.read_text(encoding="utf-8"), encoding="utf-8")
    conf_path = ddgda_conf

    step = int(caps.get("ddgda_step") or caps.get("rolling_step") or 40)
    horizon = int(caps.get("horizon") or cfg["label"].get("horizon_days") or 5)
    working_dir = ddgda_working_dir(cfg, step)

    stamp = datetime.now().strftime("%Y%m%d%H%M%S")

    class StudioDDGDA(DDGDA):
        """Unique InternalData exp name; skip completed dump stages on resume."""

        def _dump_meta_ipt(self):
            import pickle

            from qlib.contrib.meta.data_selection.dataset import InternalData
            from qlib.model.trainer import TrainerR

            if self._internal_data_path.exists():
                self.logger.info(f"reuse internal data: {self._internal_data_path}")
                return
            sim_task = self._adjust_task(self.basic_task(enable_handler_cache=False), astype=self.sim_task_model)
            sim_task = self._replace_handler_with_cache(sim_task, self.working_dir)
            if self.sim_task_model == "gbdt":
                sim_task["model"].setdefault("kwargs", {}).update(
                    {"early_stopping_rounds": None, "num_boost_round": 150}
                )
            exp_name_sim = f"data_sim_s{self.step}_{stamp}"
            internal_data = InternalData(sim_task, self.step, exp_name=exp_name_sim)
            internal_data.setup(trainer=TrainerR, trusted=self.trusted)
            with self._internal_data_path.open("wb") as f:
                pickle.dump(internal_data, f)

        def _dump_data_for_proxy_model(self):
            if Path(self.proxy_hd).exists():
                self.logger.info(f"reuse proxy handler: {self.proxy_hd}")
                return
            return super()._dump_data_for_proxy_model()

    runner = StudioDDGDA(
        conf_path=conf_path,
        horizon=horizon,
        step=step,
        working_dir=working_dir,
        exp_name=caps.get("ddgda_exp_name") or f"studio_ddgda_{stamp}",
        rolling_exp=f"studio_ddgda_tasks_{stamp}",
        trusted=True,
        sim_task_model=caps.get("sim_task_model") or "linear",
        meta_1st_train_end=caps.get("meta_1st_train_end") or "2016-12-31",
        train_start=caps.get("train_start") or "2008-01-01",
    )
    runner.run()
    ddgda_exp = caps.get("ddgda_exp_name") or f"studio_ddgda_{stamp}"
    harvested = harvest_rolling_pred(cfg, ddgda_exp, dest_name="pred_ddgda.pkl")
    out_dir = report_subdir(cfg, "dynamic_bench")
    result = {
        "ok": True,
        "mode": "ddgda",
        "model": ddgda_model,
        "market": bench_market(cfg),
        "conf_path": str(conf_path),
        "working_dir": str(working_dir),
        "exp_name": ddgda_exp,
        "harvested": harvested,
        "step": step,
        "horizon": horizon,
        "calendar_end": end,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(out_dir / "ddgda.json", result)
    dump_json(state_path(cfg, "last_ddgda.json"), result)
    return result


def run_dynamic_bench(cfg: dict[str, Any] | None = None, *, mode: str = "all") -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    mode = (mode or "all").lower()
    out: dict[str, Any] = {"started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    if mode in {"rolling", "baseline", "all"}:
        out["rolling_baseline"] = run_rolling_baseline(cfg)
    if mode in {"ddgda", "all"}:
        out["ddgda"] = run_ddgda(cfg)
    out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dump_json(state_path(cfg, "last_dynamic_bench.json"), out)
    return out
