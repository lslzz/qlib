from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.services.production import evaluation_contract as ec
from app.services.production.evaluate import compute_ic_metrics
from app.services.production.evolve import evaluate_recent_window, gate_promote

RET5 = "Ref($close, -5) / Ref($close, -1) - 1"
CAL = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=60)]


def _cfg(tmp_path: Path, expr: str = RET5) -> dict:
    root = tmp_path / "cn_data"
    (root / "calendars").mkdir(parents=True, exist_ok=True)
    (root / "calendars" / "day.txt").write_text("\n".join(CAL) + "\n", encoding="utf-8")
    return {"paths": {"provider_uri": str(root)}, "label": {"expression": expr}}


def _pred(dates, insts, seed: int = 0) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product([pd.to_datetime(list(dates)), list(insts)], names=["datetime", "instrument"])
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"score": rng.normal(size=len(idx))}, index=idx)


def test_last_mature_date_leaves_label_horizon_unobserved(tmp_path):
    cfg = _cfg(tmp_path)
    assert ec.label_horizon(cfg) == 5
    assert ec.last_mature_date(cfg) == CAL[-6]


def test_only_immature_dates_are_insufficient(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(ec.InsufficientSample):
        ec.mature_window(cfg, CAL[-3:], lookback_days=40)
    out = evaluate_recent_window({**cfg, "evolve": {}}, _pred(CAL[-3:], ["A", "B"]))
    assert out["status"] == "pending" and out["ic_main_board"] is None


def test_mature_window_skip_last_reserves_later_dates(tmp_path):
    cfg = _cfg(tmp_path)
    sel = ec.mature_window(cfg, CAL, lookback_days=20, skip_last=10)
    val = ec.mature_window(cfg, CAL, lookback_days=10)
    assert sel[1] < val[0]
    assert val[1] == CAL[-6]


def test_pred_dates_rejects_duplicate_keys():
    p = _pred(CAL[:2], ["A"])
    with pytest.raises(ValueError, match="duplicate"):
        ec.pred_dates(pd.concat([p, p]))


def test_icir_is_undefined_for_a_single_day_or_constant_ic():
    insts = [f"S{i}" for i in range(8)]
    pred = _pred(CAL[:1], insts)
    one_day = compute_ic_metrics(pred, pred["score"] * 2.0)
    assert one_day["ic_mean"] == pytest.approx(1.0) and one_day["icir"] is None
    pred2 = _pred(CAL[:3], insts, seed=1)
    constant = compute_ic_metrics(pred2, pred2["score"] + 1.0)
    assert constant["n_days"] == 3 and constant["icir"] is None


def test_explicit_zero_threshold_is_kept():
    from app.services.production.train_ensemble import _ensemble_blend_params

    assert ec.threshold({"x": 0}, "x", 0.5) == 0.0
    assert ec.threshold({"x": None}, "x", 0.5) == 0.5
    *_, min_w, max_w = _ensemble_blend_params({"ensemble": {"min_model_weight": 0, "max_model_weight": 0.6}})
    assert (min_w, max_w) == (0.0, 0.6)
    ev = lambda ic, ir: {"ic_main_board": {"ic_mean": ic, "icir": ir}}
    assert gate_promote(ev(0.05, 0.3), ev(0.05, 0.3), {"promote_min_ic_lift": 0, "promote_min_icir_lift": 0}, require_long=False)[0]
    assert not gate_promote(ev(0.05, 0.3), ev(0.05, 0.3), {"promote_min_ic_lift": 0.001}, require_long=False)[0]


def test_missing_evidence_is_pending_not_accept():
    ev = lambda ic, ir: {"ic_main_board": {"ic_mean": ic, "icir": ir}}
    assert gate_promote({}, ev(0.05, 0.3), {}) == (False, "pending:champion_ic_missing")
    assert gate_promote(ev(0.05, 0.3), {}, {}) == (False, "pending:challenger_ic_missing")
    assert gate_promote(ev(0.01, None), ev(0.09, 0.5), {}) == (False, "pending:icir_undefined")


def test_common_sample_discloses_coverage_and_refuses_thin_overlap(tmp_path):
    cfg = _cfg(tmp_path)
    seen = []

    def _evaluate(cfg, pred, start=None, end=None):
        seen.append((pred.index, start, end))
        return {"ic_main_board": {"ic_mean": 0.01, "icir": 0.1}}

    champ = _pred(CAL, [f"S{i}" for i in range(30)])
    chal = _pred(CAL[5:], [f"S{i}" for i in range(20)], seed=2)
    thin = ec.compare_on_common_sample(cfg, champ, chal, lookback_days=20, evaluate=_evaluate)
    assert thin["status"] == "pending" and thin["reason"].startswith("coverage_below_0.9")
    assert thin["coverage"]["challenger"] == 1.0 and thin["coverage"]["champion"] == pytest.approx(0.6667)
    assert seen == []

    ok = ec.compare_on_common_sample(cfg, champ, chal, lookback_days=20, min_coverage=0.5, evaluate=_evaluate)
    assert ok["status"] == "ok"
    assert ok["range"] == {"start": CAL[-25], "end": CAL[-6], "n_days": 20}
    (a_idx, a_s, a_e), (b_idx, b_s, b_e) = seen
    assert a_idx.equals(b_idx) and (a_s, a_e) == (b_s, b_e) == (CAL[-25], CAL[-6])
    assert len(a_idx) == ok["coverage"]["common_rows"] == 20 * 20


def test_common_sample_without_mature_overlap_is_pending(tmp_path):
    cfg = _cfg(tmp_path)
    out = ec.compare_on_common_sample(cfg, _pred(CAL[:20], ["A"]), _pred(CAL[-4:], ["A"]), lookback_days=20)
    assert out["status"] == "pending" and out["reason"].startswith("insufficient_sample")


def test_capped_weights_respect_bounds_exactly():
    scores = {"lgb": 0.9, "xgb": 0.1, "cat": 0.05, "mlp": 0.02, "lin": -0.3}
    w = ec.capped_weights(scores, temperature=0.03, min_weight=0.05, max_weight=0.35)
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)
    assert max(w.values()) <= 0.35 + 1e-6 and min(w.values()) >= 0.05 - 1e-6
    assert w["lgb"] == pytest.approx(0.35, abs=1e-6)
    flat = ec.capped_weights({"a": -1.0, "b": 0.0, "c": -0.2}, temperature=0.05, min_weight=0.0, max_weight=1.0)
    assert all(v == pytest.approx(1 / 3, abs=1e-6) for v in flat.values())


@pytest.mark.parametrize(
    "scores,lo,hi",
    [({"a": 1.0, "b": 0.5}, 0.05, 0.35), ({"a": 1.0, "b": 0.5, "c": 0.1}, 0.4, 0.9), ({"a": float("nan")}, 0, 1)],
)
def test_capped_weights_refuse_infeasible_or_non_finite(scores, lo, hi):
    with pytest.raises(ValueError):
        ec.capped_weights(scores, temperature=0.05, min_weight=lo, max_weight=hi)


class _LabelDataset:
    def __init__(self, label: pd.Series):
        self.label = label

    def prepare(self, segment, col_set="label", data_key="infer"):
        return self.label.to_frame("LABEL0")


def _valid_maps(n_days: int):
    insts = [f"SH60{i:04d}" for i in range(25)]
    label = _pred(CAL[:n_days], insts, seed=3)["score"]
    rng = np.random.default_rng(4)
    good = (label + rng.normal(scale=0.5, size=len(label))).to_frame("score")
    weak = (label + rng.normal(scale=3.0, size=len(label))).to_frame("score")
    return label, {"good": good, "weak": weak, "noise": _pred(CAL[:n_days], insts, seed=5)}


def test_valid_icir_weights_refuse_short_or_missing_evidence(monkeypatch):
    import types

    import qlib.data

    from app.services.production import train_ensemble as te

    def _no_provider(*a, **k):
        raise RuntimeError("no provider")

    monkeypatch.setattr(qlib.data, "D", types.SimpleNamespace(instruments=lambda *a, **k: "all", features=_no_provider))
    monkeypatch.setattr(te, "filter_pred_tradeable", lambda pred, cfg: pred)
    cfg = {"label": {"expression": RET5}, "market": {"instruments": "all"}}

    label, maps = _valid_maps(6)
    with pytest.raises(ec.InsufficientSample, match="only 6 valid days"):
        te.compute_valid_icir_weights(cfg, _LabelDataset(label), maps, valid_segment=("a", "b"))

    class _Broken:
        def prepare(self, *a, **k):
            raise RuntimeError("no labels")

    with pytest.raises(ec.InsufficientSample, match="valid labels unavailable"):
        te.compute_valid_icir_weights(cfg, _Broken(), maps, valid_segment=("a", "b"))

    label, maps = _valid_maps(30)
    weights, metrics = te.compute_valid_icir_weights(
        cfg, _LabelDataset(label), maps, temperature=0.05, min_weight=0.05, max_weight=0.6, valid_segment=("a", "b")
    )
    assert set(weights) == set(maps) and sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert weights["good"] == pytest.approx(0.6, abs=1e-6) and min(weights.values()) >= 0.05 - 1e-6
    assert all(m["n_days"] == 30 for m in metrics.values())


def test_icir_uses_sample_standard_deviation():
    insts = [f"S{i}" for i in range(20)]
    pred = _pred(CAL[:5], insts, seed=8)
    label = pred["score"] + np.random.default_rng(9).normal(size=len(pred))
    ics = pd.Series([pred.loc[d, "score"].corr(label.loc[d]) for d in pd.to_datetime(CAL[:5])])
    assert compute_ic_metrics(pred, label)["icir"] == pytest.approx(ics.mean() / ics.std(ddof=1), abs=1e-6)


def test_topk_selects_before_settling_labels(monkeypatch):
    from app.services.production import evaluate

    monkeypatch.setattr(evaluate, "filter_pred_tradeable", lambda pred, cfg: pred)
    insts = ["C", "B", "A", "D"]
    idx = pd.MultiIndex.from_product([pd.to_datetime(CAL[:3]), insts], names=["datetime", "instrument"])
    pred = pd.DataFrame({"score": [4.0, 2.0, 2.0, 0.0] * 3}, index=idx)
    label = pd.Series([-1.0, 5.0, 2.0, 9.0] * 3, index=idx)
    label.loc[(pd.Timestamp(CAL[1]), "C")] = np.nan
    out = evaluate.topk_hit_rate(pred, label.swaplevel(), {}, topk=2)
    assert out["days"] == 2 and out["hit_days"] == 2
    assert out["incomplete_dates"] == [CAL[1]] and out["missing_label_rate"] == pytest.approx(1 / 6, abs=1e-4)
    label.loc[(pd.Timestamp(CAL[2]), "A")] = -5.0
    assert evaluate.topk_hit_rate(pred, label, {}, topk=2)["hit_rate"] == 0.5


def test_selection_and_validation_are_purged(tmp_path):
    cfg = _cfg(tmp_path)
    _, sel_end, _ = ec.mature_window(cfg, CAL, lookback_days=20, skip_last=ec.selection_skip(cfg, 10))
    val_start, _, _ = ec.mature_window(cfg, CAL, lookback_days=10)
    assert ec.assert_purged(cfg, sel_end, val_start) == 5
    with pytest.raises(ValueError, match="purge gap"):
        ec.assert_purged(cfg, CAL[CAL.index(val_start) - 1], val_start)


def test_index_normalization_and_future_dates(tmp_path):
    cfg = _cfg(tmp_path)
    p = _pred(CAL, ["SH600000", "SH600001"])
    odd = p.swaplevel()
    assert ec.normalize_index(odd).equals(p)
    late = _pred(CAL + ["2027-01-04"], ["SH600000"])
    assert ec.compare_on_common_sample(cfg, p, late, lookback_days=20)["reason"].startswith("future_dates")
