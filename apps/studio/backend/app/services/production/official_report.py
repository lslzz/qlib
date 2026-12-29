"""Capability #7: official qlib.contrib.report graphs from portfolio artifacts."""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.common import dump_json, ensure_qlib, report_subdir, state_path
from app.services.production.config import load_pipeline_config


def _save_plotly_figures(figs: Any, out_dir: Path, prefix: str) -> list[str]:
    saved: list[str] = []
    if figs is None:
        return saved
    if not isinstance(figs, (list, tuple)):
        figs = [figs]
    for i, fig in enumerate(figs):
        path = out_dir / f"{prefix}_{i}.html"
        try:
            if hasattr(fig, "write_html"):
                fig.write_html(str(path))
                saved.append(str(path))
            elif hasattr(fig, "to_html"):
                path.write_text(fig.to_html(), encoding="utf-8")
                saved.append(str(path))
        except Exception as e:
            dump_json(out_dir / f"{prefix}_{i}_error.json", {"error": str(e)})
    return saved


def _build_pred_label(cfg: dict[str, Any], pred: pd.DataFrame) -> pd.DataFrame:
    """Join production score with forward label (same expression as pipeline)."""
    from qlib.data import D

    label_expr = cfg["label"]["expression"]
    market = cfg["market"]["instruments"]
    dates = pred.index.get_level_values("datetime")
    start, end = str(pd.Timestamp(dates.min()).date()), str(pd.Timestamp(dates.max()).date())
    features_df = D.features(D.instruments(market), [label_expr], start, end)
    features_df.columns = ["label"]
    # align index names
    if isinstance(features_df.index, pd.MultiIndex):
        # D.features usually (instrument, datetime)
        if list(features_df.index.names) != list(pred.index.names):
            # try swap if needed
            if set(features_df.index.names) == set(pred.index.names):
                features_df = features_df.reorder_levels(pred.index.names)
    joined = pd.concat([pred[["score"]], features_df], axis=1, join="inner")
    return joined.dropna()


def run_official_report(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Generate analysis_position / analysis_model graphs into report dir."""
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)

    from qlib.contrib.evaluate import risk_analysis
    from qlib.contrib.report import analysis_model, analysis_position

    out_dir = report_subdir(cfg, "official_report")
    artifacts: dict[str, Any] = {"graphs": {}, "sources": {}}

    soft = Path(cfg["paths"]["report_dir"]) / "portfolio_soft_topk" / "report_normal.pkl"
    positions_path = Path(cfg["paths"]["report_dir"]) / "portfolio_soft_topk" / "positions.pkl"
    report_normal = None
    positions = None
    if soft.exists():
        report_normal = pd.read_pickle(soft)
        artifacts["sources"]["report_normal"] = str(soft)
        if positions_path.exists():
            with positions_path.open("rb") as f:
                positions = pickle.load(f)
            artifacts["sources"]["positions"] = str(positions_path)
    else:
        from app.services.production.portfolio_run import run_soft_topk

        res = run_soft_topk(cfg)
        if res.get("status") == "blocked":
            artifacts["sources"]["report_normal_blocked"] = res.get("blocked_reason")
        soft = Path(cfg["paths"]["report_dir"]) / "portfolio_soft_topk" / "report_normal.pkl"
        report_normal = pd.read_pickle(soft) if soft.exists() else None
        artifacts["sources"]["report_normal"] = str(soft)
        if positions_path.exists():
            with positions_path.open("rb") as f:
                positions = pickle.load(f)

    if report_normal is not None:
        try:
            figs = analysis_position.report_graph(report_normal, show_notebook=False)
            artifacts["graphs"]["report_graph"] = _save_plotly_figures(figs, out_dir, "report_graph")
        except Exception as e:
            artifacts["graphs"]["report_graph_error"] = str(e)
        try:
            analysis = {
                "excess_return_without_cost": risk_analysis(
                    report_normal["return"] - report_normal["bench"]
                ),
                "excess_return_with_cost": risk_analysis(
                    report_normal["return"] - report_normal["bench"] - report_normal["cost"]
                ),
            }
            analysis_df = pd.concat(analysis)
            figs = analysis_position.risk_analysis_graph(analysis_df, report_normal, show_notebook=False)
            artifacts["graphs"]["risk_analysis_graph"] = _save_plotly_figures(figs, out_dir, "risk_analysis")
        except Exception as e:
            artifacts["graphs"]["risk_analysis_graph_error"] = str(e)

    from app.services.production.publication import current_signal_paths

    from app.services.production.evaluate import report_identity

    cur = current_signal_paths(cfg)
    pred_path = cur["pred"]
    soft_state = Path(cfg["paths"]["state_dir"]) / "last_soft_topk.json"
    if soft_state.is_file():
        import json

        st = json.loads(soft_state.read_text(encoding="utf-8")) or {}
        sig = st.get("signal") or {}
        artifacts["sources"]["report_normal_release_id"] = sig.get("release_id") or st.get("release_id")
    if pred_path.exists():
        try:
            with pred_path.open("rb") as f:
                pred = pickle.load(f)
            if isinstance(pred, pd.Series):
                pred = pred.to_frame(name="score")
            elif "score" not in pred.columns:
                num = pred.select_dtypes("number").columns
                pred = pred.rename(columns={num[0]: "score"})[["score"]]
            pred_label = _build_pred_label(cfg, pred)
            pred_label.to_pickle(out_dir / "pred_label.pkl")
            artifacts["sources"]["pred_label"] = str(out_dir / "pred_label.pkl")
            figs = analysis_position.score_ic_graph(pred_label, show_notebook=False)
            artifacts["graphs"]["score_ic_graph"] = _save_plotly_figures(figs, out_dir, "score_ic")
            figs = analysis_model.model_performance_graph(pred_label, show_notebook=False)
            artifacts["graphs"]["model_performance_graph"] = _save_plotly_figures(
                figs, out_dir, "model_performance"
            )
        except Exception as e:
            artifacts["graphs"]["pred_label_graphs_error"] = str(e)

    summary = {
        "ok": True,
        "identity": report_identity(cfg, cur),
        "report_dir": str(out_dir),
        "artifacts": artifacts,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(out_dir / "summary.json", summary)
    dump_json(state_path(cfg, "last_official_report.json"), summary)
    return summary
