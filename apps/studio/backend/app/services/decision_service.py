"""Decision Terminal: latest finished run → summary + curves + TopK scores."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.services.backtest_analyzer import get_backtest_summary, get_return_curves
from app.services.backtest_artifact_loader import find_artifact, load_pickle_artifact
from app.services.experiment_service import list_experiments, list_runs

_PRED_CANDIDATES = ["pred.pkl", "predictions.pkl"]


def _check_mlflow() -> tuple[bool, str | None]:
    try:
        import mlflow  # noqa: F401

        return True, None
    except ImportError:
        return False, "mlflow is not installed"


# Production ensemble experiment only stores pred*.pkl — not PortAna artifacts.
_EXCLUDE_EXPERIMENTS = {"studio_production"}


def _latest_finished_run(
    tracking_uri: str,
    *,
    exclude_experiments: set[str] | None = None,
) -> dict[str, Any] | None:
    available, err = _check_mlflow()
    if not available:
        raise RuntimeError(err)

    skip = exclude_experiments if exclude_experiments is not None else _EXCLUDE_EXPERIMENTS
    experiments = list_experiments(tracking_uri).get("experiments", [])
    best: dict[str, Any] | None = None
    best_key = ""

    for exp in experiments:
        exp_name = (exp.get("name") or "").strip()
        if exp_name in skip:
            continue
        exp_id = exp.get("experiment_id")
        if not exp_id:
            continue
        runs = list_runs(exp_id, tracking_uri).get("runs", [])
        for run in runs:
            status = (run.get("status") or "").upper()
            if status not in {"FINISHED", "RUNNING"}:
                continue
            # Prefer latest end_time ISO string; fall back to start_time
            key = run.get("end_time") or run.get("start_time") or ""
            if key >= best_key:
                best_key = key
                best = {
                    "run_id": run.get("run_id"),
                    "experiment_id": exp_id,
                    "experiment_name": exp_name,
                    "run_name": run.get("run_id"),
                    "status": status,
                    "start_time": run.get("start_time"),
                    "end_time": run.get("end_time"),
                }
    return best


def _extract_topk(pred: Any, topk: int = 20) -> tuple[list[dict[str, Any]], str | None, list[str]]:
    warnings: list[str] = []
    if pred is None:
        return [], None, ["pred artifact is empty"]

    if isinstance(pred, pd.DataFrame):
        df = pred.copy()
    elif isinstance(pred, pd.Series):
        df = pred.to_frame(name="score")
    else:
        try:
            df = pd.DataFrame(pred)
        except Exception:
            return [], None, [f"Unsupported pred type: {type(pred)}"]

    if df.empty:
        return [], None, ["pred dataframe is empty"]

    score_col = None
    for cand in ("score", "pred", "prediction", "label"):
        if cand in df.columns:
            score_col = cand
            break
    if score_col is None:
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric:
            return [], None, ["No numeric score column in pred.pkl"]
        score_col = numeric[0]
        warnings.append(f"Using column '{score_col}' as score")

    work = df[[score_col]].copy()
    work.columns = ["score"]

    asof = None
    if isinstance(work.index, pd.MultiIndex):
        names = list(work.index.names)
        work = work.reset_index()
        dt_col = names[0] if names and names[0] else work.columns[0]
        inst_col = names[1] if len(names) > 1 and names[1] else work.columns[1]
        work = work.rename(columns={dt_col: "datetime", inst_col: "instrument"})
    else:
        work = work.reset_index()
        if "instrument" not in work.columns:
            first = work.columns[0]
            work = work.rename(columns={first: "instrument"})
        if "datetime" not in work.columns:
            work["datetime"] = None

    work["score"] = pd.to_numeric(work["score"], errors="coerce")
    work = work.dropna(subset=["score"])

    if "datetime" in work.columns and work["datetime"].notna().any():
        work["datetime"] = pd.to_datetime(work["datetime"], errors="coerce")
        asof_ts = work["datetime"].max()
        if pd.notna(asof_ts):
            asof = str(asof_ts.date()) if hasattr(asof_ts, "date") else str(asof_ts)
            day = work[work["datetime"] == asof_ts]
        else:
            day = work
    else:
        day = work

    day = day.sort_values("score", ascending=False).head(topk)
    items: list[dict[str, Any]] = []
    for i, row in enumerate(day.itertuples(index=False), start=1):
        dt = getattr(row, "datetime", None)
        dt_str = None
        if dt is not None and pd.notna(dt):
            dt_str = str(dt.date()) if hasattr(dt, "date") else str(dt)
        items.append(
            {
                "rank": i,
                "instrument": str(getattr(row, "instrument")),
                "score": float(getattr(row, "score")),
                "datetime": dt_str or asof,
            }
        )
    return items, asof, warnings


def _scores_from_pred(pred: Any, run_id: str | None, warnings: list[str]) -> dict[str, Any]:
    if isinstance(pred, pd.Series):
        df = pred.to_frame(name="score")
    elif isinstance(pred, pd.DataFrame):
        df = pred.copy()
    else:
        return {"run_id": run_id, "asof": None, "scores": {}, "warnings": warnings + ["bad pred type"]}

    score_col = None
    for cand in ("score", "pred", "prediction", "label"):
        if cand in df.columns:
            score_col = cand
            break
    if score_col is None:
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric:
            return {"run_id": run_id, "asof": None, "scores": {}, "warnings": warnings + ["no score col"]}
        score_col = numeric[0]

    work = df[[score_col]].copy()
    work.columns = ["score"]
    asof = None
    if isinstance(work.index, pd.MultiIndex):
        names = list(work.index.names)
        work = work.reset_index()
        dt_col = names[0] if names and names[0] else work.columns[0]
        inst_col = names[1] if len(names) > 1 and names[1] else work.columns[1]
        work = work.rename(columns={dt_col: "datetime", inst_col: "instrument"})
        work["datetime"] = pd.to_datetime(work["datetime"], errors="coerce")
        asof_ts = work["datetime"].max()
        if pd.notna(asof_ts):
            asof = str(asof_ts.date())
            work = work[work["datetime"] == asof_ts]
    else:
        work = work.reset_index()
        if "instrument" not in work.columns:
            work = work.rename(columns={work.columns[0]: "instrument"})

    work["score"] = pd.to_numeric(work["score"], errors="coerce")
    work = work.dropna(subset=["score"])
    scores = {str(r.instrument): float(r.score) for r in work.itertuples(index=False)}
    return {"run_id": run_id, "asof": asof, "scores": scores, "warnings": warnings}


def load_latest_day_scores(tracking_uri: str) -> dict[str, Any]:
    """Load full cross-section scores for the latest pred date.

    Prefer Studio production signal (ensemble) when present; else MLflow latest run.
    Returns: {run_id, asof, scores: {instrument: score}, warnings}
    """
    warnings: list[str] = []
    # Route 3/4: production published signal
    try:
        from app.services.production.config import load_pipeline_config
        from app.services.production.publication import current_signal_paths
        import pickle

        cfg = load_pipeline_config()
        cur = current_signal_paths(cfg)
        sp = cur["pred"]
        if sp.exists():
            with sp.open("rb") as f:
                prod_pred = pickle.load(f)
            meta = {}
            mp = cur["meta"]
            if mp.exists():
                import json

                meta = json.loads(mp.read_text(encoding="utf-8"))
            out = _scores_from_pred(
                prod_pred,
                meta.get("run_id") or "production",
                warnings + ["source=production_signal"],
            )
            if out.get("scores"):
                if meta.get("asof") and not out.get("asof"):
                    out["asof"] = meta["asof"]
                out["release_id"] = cur.get("release_id")
                from app.services.production.publication import official_days, open_release, provenance_of

                own = {**{k: meta.get(k) for k in ("release_id", "model_version", "published_at", "effective_from",
                                                   "data_version")},
                       "owner": meta.get("release_id"), "problem": "legacy_unverified",
                       "data_quality": (meta.get("data_admission") or {}).get("status")}
                if cur.get("release_id") and out.get("asof"):
                    day = str(out["asof"])[:10]
                    own = official_days(cfg, open_release(cfg, cur["release_id"]), [day], official=prod_pred)[day]
                    out["model_bundle"] = own.get("bundle")
                out.update(provenance_of(own))
                return out
    except Exception as e:
        warnings.append(f"production signal skipped: {e}")

    latest = _latest_finished_run(tracking_uri)
    if not latest or not latest.get("run_id"):
        return {"run_id": None, "asof": None, "scores": {}, "warnings": warnings + ["No MLflow runs"]}

    run_id = latest["run_id"]
    pred = None
    art = find_artifact(run_id, _PRED_CANDIDATES, "pred.pkl", tracking_uri)
    resolved = art.get("resolved_as")
    if resolved:
        loaded = load_pickle_artifact(run_id, resolved, tracking_uri)
        pred = loaded.get("data")
        warnings.extend(loaded.get("warnings") or [])
    else:
        for cand in _PRED_CANDIDATES:
            loaded = load_pickle_artifact(run_id, cand, tracking_uri)
            if loaded.get("data") is not None:
                pred = loaded["data"]
                warnings.extend(loaded.get("warnings") or [])
                break
        if pred is None:
            warnings.append("pred.pkl not found")
            return {"run_id": run_id, "asof": None, "scores": {}, "warnings": warnings}

    return _scores_from_pred(pred, run_id, warnings)


def _load_production_portfolio_fallback() -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Load summary + NAV curves from production TopkDropout report if available."""
    import json

    from app.services.production.config import load_pipeline_config
    from app.services.production.research_store import locate

    cfg = load_pipeline_config()

    rdir = locate(cfg, "report_dir", "portfolio_topk_dropout")
    summary: dict[str, Any] = {}
    curves: list[dict[str, Any]] = []
    sources: list[str] = []

    sp = rdir / "summary.json"
    if sp.exists():
        try:
            raw = json.loads(sp.read_text(encoding="utf-8")) or {}
            if raw.get("status") == "blocked":
                return {}, [], []
            an = raw.get("analysis") or {}
            wo = (an.get("excess_return_without_cost") or {}).get("risk") or {}
            wi = (an.get("excess_return_with_cost") or {}).get("risk") or {}
            summary = {
                "annualized_return": wi.get("annualized_return") or wo.get("annualized_return"),
                "information_ratio": wi.get("information_ratio") or wo.get("information_ratio"),
                "max_drawdown": wi.get("max_drawdown") or wo.get("max_drawdown"),
                "excess_return_without_cost_annualized_return": wo.get("annualized_return"),
                "excess_return_without_cost_information_ratio": wo.get("information_ratio"),
                "excess_return_without_cost_max_drawdown": wo.get("max_drawdown"),
                "excess_return_with_cost_annualized_return": wi.get("annualized_return"),
                "excess_return_with_cost_information_ratio": wi.get("information_ratio"),
                "excess_return_with_cost_max_drawdown": wi.get("max_drawdown"),
            }
            sources.append("production:portfolio_topk_dropout/summary.json")
        except Exception:
            pass

    rp = rdir / "report_normal.pkl"
    if rp.exists():
        try:
            df = pd.read_pickle(rp)
            if isinstance(df, pd.DataFrame) and not df.empty and "return" in df.columns:
                df = df.sort_index()
                ret = pd.to_numeric(df["return"], errors="coerce").fillna(0.0)
                cost = pd.to_numeric(df["cost"], errors="coerce").fillna(0.0) if "cost" in df.columns else 0.0
                bench = pd.to_numeric(df["bench"], errors="coerce").fillna(0.0) if "bench" in df.columns else 0.0
                net = ret - cost
                strat_nav = (1.0 + net).cumprod()
                bench_nav = (1.0 + bench).cumprod()
                excess_nav = (1.0 + (net - bench)).cumprod()
                dd = strat_nav / strat_nav.cummax() - 1.0
                for i, dt in enumerate(df.index):
                    dt_str = str(dt.date()) if hasattr(dt, "date") else str(dt)[:10]
                    curves.append(
                        {
                            "date": dt_str,
                            "strategy_nav": round(float(strat_nav.iloc[i]), 6),
                            "benchmark_nav": round(float(bench_nav.iloc[i]), 6),
                            "excess_nav": round(float(excess_nav.iloc[i]), 6),
                            "drawdown": round(float(dd.iloc[i]), 6),
                            "daily_return": round(float(net.iloc[i]), 6),
                            "benchmark_return": round(float(bench.iloc[i]), 6),
                            "cost": round(float(cost.iloc[i]) if hasattr(cost, "iloc") else float(cost), 6),
                        }
                    )
                sources.append("production:portfolio_topk_dropout/report_normal.pkl")
        except Exception:
            pass

    return summary, curves, sources


def get_decision_overview(tracking_uri: str, topk: int = 20) -> dict[str, Any]:
    warnings: list[str] = []
    sources: list[str] = []

    latest = _latest_finished_run(tracking_uri) or {}
    run_id = latest.get("run_id")

    summary: dict[str, Any] = {}
    curves: list[dict[str, Any]] = []
    topk_items: list[dict[str, Any]] = []
    topk_asof = None

    # 1) Prefer live production champion signal for TopK (tradeable main-board first,
    #    matching account permissions across leaders/focus; fallback to pred_latest.pkl)
    try:
        import json
        import pickle
        from app.services.production.config import load_pipeline_config
        from app.services.production.publication import current_signal_paths

        cur = current_signal_paths(load_pipeline_config())
        sp_latest, sp_trade = cur["pred"], cur["tradeable"]
        sp = sp_trade if sp_trade.exists() else sp_latest
        if sp.exists():
            with sp.open("rb") as f:
                prod_pred = pickle.load(f)
            topk_items, topk_asof, pred_warnings = _extract_topk(prod_pred, topk=topk)
            warnings.extend(pred_warnings)
            if topk_items:
                sources.append(f"production:{sp.name}")
                mp = cur["meta"]
                if mp.exists():
                    meta = json.loads(mp.read_text(encoding="utf-8")) or {}
                    if meta.get("asof") and not topk_asof:
                        topk_asof = meta["asof"]
                    if not run_id and meta.get("run_id"):
                        run_id = meta["run_id"]
    except Exception as e:
        warnings.append(f"production signal fallback failed: {e}")

    # 2) Try MLflow latest run summary/curves (and TopK if production signal missing)
    mlflow_warnings: list[str] = []
    if run_id:
        summary_resp = get_backtest_summary(run_id, tracking_uri)
        curve_resp = get_return_curves(run_id, tracking_uri)
        summary = summary_resp.get("summary") or {}
        curves = curve_resp.get("curves") or []
        mlflow_warnings.extend(summary_resp.get("warnings") or [])
        mlflow_warnings.extend(curve_resp.get("warnings") or [])
        sources.extend(summary_resp.get("sources") or [])

        if not topk_items:
            art = find_artifact(run_id, _PRED_CANDIDATES, "pred.pkl", tracking_uri)
            resolved_path = art.get("resolved_as")
            if not resolved_path and art.get("path"):
                for cand in _PRED_CANDIDATES:
                    loaded_try = load_pickle_artifact(run_id, cand, tracking_uri)
                    if loaded_try.get("data") is not None:
                        resolved_path = cand
                        topk_items, topk_asof, pred_warnings = _extract_topk(loaded_try["data"], topk=topk)
                        warnings.extend(pred_warnings)
                        warnings.extend(loaded_try.get("warnings") or [])
                        sources.append(cand)
                        break
            elif resolved_path:
                loaded = load_pickle_artifact(run_id, resolved_path, tracking_uri)
                if loaded.get("data") is not None:
                    topk_items, topk_asof, pred_warnings = _extract_topk(loaded["data"], topk=topk)
                    warnings.extend(pred_warnings)
                    warnings.extend(loaded.get("warnings") or [])
                    sources.append(resolved_path)
                else:
                    mlflow_warnings.extend(loaded.get("warnings") or ["Failed to load pred.pkl"])
            else:
                mlflow_warnings.append("pred.pkl not found for latest run")
                mlflow_warnings.extend(art.get("warnings") or [])

    # 3) Fallback to production TopkDropout backtest summary/curves when MLflow run lacks them
    has_summary = isinstance(summary, dict) and any(v is not None for v in summary.values())
    if not has_summary or not curves:
        try:
            p_summary, p_curves, p_sources = _load_production_portfolio_fallback()
            if not has_summary and p_summary:
                summary = p_summary
                has_summary = True
            if not curves and p_curves:
                curves = p_curves
            sources.extend(p_sources)
        except Exception as e:
            warnings.append(f"production portfolio fallback failed: {e}")

    # Only surface noisy MLflow missing-artifact warnings if fallback also failed
    if not topk_items or (not has_summary and not curves):
        warnings.extend(mlflow_warnings)

    base = dict(latest) if latest else {"run_id": run_id or "production", "status": "FINISHED"}
    return {
        **base,
        "summary": summary,
        "curves": curves,
        "topk": topk_items,
        "topk_asof": topk_asof,
        "sources": sources,
        "warnings": warnings,
    }
