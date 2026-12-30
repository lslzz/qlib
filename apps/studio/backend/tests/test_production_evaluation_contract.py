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
    assert thin["coverage"]["challenger"] == 1.0 and thin["coverage"]["champion"] == pytest.approx(2 / 3)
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
    def __init__(self, label: pd.Series, expr: str = RET5, pool: str = "all"):
        import types

        self.label = label
        self.handler = types.SimpleNamespace(instruments=pool, data_loader=types.SimpleNamespace(
            fields={"label": ([expr], ["LABEL0"])}))
        self.segments = {"valid": (CAL[0], CAL[-1])}

    def prepare(self, segment, col_set="label", data_key="infer"):
        assert data_key == "raw"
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
    cfg = {"label": {"expression": RET5}, "market": {"instruments": "all"}}
    seg = (CAL[0], CAL[-1])

    label, maps = _valid_maps(6)
    with pytest.raises(ec.InsufficientSample, match="only 6 valid days"):
        te.compute_valid_icir_weights(cfg, _LabelDataset(label), maps, valid_segment=seg)

    class _Broken:
        def prepare(self, *a, **k):
            raise RuntimeError("no labels")

    for bad in (_Broken(), _LabelDataset(label, expr="$close"), _LabelDataset(label, pool="csi300")):
        with pytest.raises(ec.InsufficientSample, match="valid labels unavailable"):
            te.compute_valid_icir_weights(cfg, bad, maps, valid_segment=seg)

    label, maps = _valid_maps(30)
    weights, metrics = te.compute_valid_icir_weights(
        cfg, _LabelDataset(label), maps, temperature=0.05, min_weight=0.05, max_weight=0.6, valid_segment=seg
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


def _scoped(tmp_path, codes, pool="csi800"):
    cfg = _cfg(tmp_path)
    d = Path(cfg["paths"]["provider_uri"]) / "instruments"
    d.mkdir(exist_ok=True)
    (d / f"{pool}.txt").write_text("".join(f"{c}\t{CAL[0]}\t{CAL[-1]}\n" for c in codes))
    cfg["market"] = {"instruments": "csi300", "train_instruments": pool, "benchmark": "SH000300"}
    return cfg


def _labels(monkeypatch, label):
    from app.services.production import evaluate

    monkeypatch.setattr(evaluate, "_label_frame", lambda cfg, s, e: label)


def test_ae12_coverage_counts_finite_scores_and_settled_labels(tmp_path, monkeypatch):
    codes = [f"SH60{i:04d}" for i in range(100)]
    cfg = _scoped(tmp_path, codes)
    days = CAL[:10]
    a, b = _pred(days, codes, 1), _pred(days, codes, 2)
    pos = np.tile(np.arange(100), len(days))
    b.loc[pos >= 60, "score"] = np.nan
    label = _pred(days, codes, 3)["score"].copy()
    label[pos >= 54] = np.nan
    _labels(monkeypatch, label)
    out = ec.compare_on_common_sample(cfg, a, b, lookback_days=10, window=(days[0], days[-1]))
    assert out["status"] == "pending" and out["reason"].startswith("coverage_below")
    r = out["rates"]
    assert (r["C/A"]["num"], r["C/A"]["den"]) == (600, 1000)
    assert (r["Y/C"]["num"], r["Y/C"]["den"]) == (540, 600)
    assert out["coverage"]["champion"] == pytest.approx(0.6) and out["coverage"]["label_coverage"] == pytest.approx(0.9)
    assert out["coverage"]["challenger_nonfinite"] == 400 and r["B/E"]["below_floor"] == days
    row = out["days"][0]
    assert {"session", "scope_id", "expected", "finite_base", "finite_candidate", "finite_both", "mature_labeled",
            "ic_valid", "rank_ic_valid", "topk_complete_base", "topk_complete_candidate", "reason_codes"} <= set(row)


@pytest.mark.parametrize("how", ["nan", "absent", "inf"])
def test_unsettled_leader_is_never_replaced_by_the_eleventh(tmp_path, monkeypatch, how):
    from app.services.production import evaluate

    codes = [f"SH60{i:04d}" for i in range(11)]
    cfg = _scoped(tmp_path, codes)
    idx = pd.MultiIndex.from_product([pd.to_datetime(CAL[:2]), codes], names=["datetime", "instrument"])
    pred = pd.DataFrame({"score": np.tile(np.arange(11, 0, -1, dtype=float), 2)}, index=idx)
    clean = pd.Series(np.tile(np.linspace(-0.1, 0.1, 11), 2), index=idx)
    label = clean.copy()
    lead = (pd.Timestamp(CAL[0]), codes[0])
    if how == "absent":
        label = label.drop(lead)
    else:
        label[lead] = np.nan if how == "nan" else np.inf
    _labels(monkeypatch, label)
    top = evaluate.lock_topk(pred["score"], evaluate.load_labels(cfg, CAL[0], CAL[1]), 10)
    assert list(top.loc[pd.Timestamp(CAL[0])].index) == codes[:10]
    out = ec.compare_on_common_sample(cfg, pred, pred, lookback_days=2, min_days=1, window=(CAL[0], CAL[1]))
    t = out["champion"]["topk_main_board"]
    assert t["incomplete_dates"] == [CAL[0]] and t["unsettled"] == 1 and t["days"] == 1
    assert t["selection_digest"] == evaluate.topk_hit_rate(pred, clean, cfg)["selection_digest"]
    assert t["metric"] == "topk_positive_label_day_rate"


def test_topk_is_locked_on_each_side_independently(tmp_path, monkeypatch):
    from app.services.production import evaluate

    codes = [f"SH60{i:04d}" for i in range(12)]
    cfg = _scoped(tmp_path, codes)
    a = _pred(CAL[:3], codes, 1)
    leader = a.loc[pd.Timestamp(CAL[0]), "score"].idxmax()
    b = a.drop((pd.Timestamp(CAL[0]), leader))
    label = _pred(CAL[:3], codes, 2)["score"]
    r = evaluate.evaluate_pair(cfg, a, b, CAL[:3], label=label)
    alone = evaluate.evaluate_pair(cfg, a, a, CAL[:3], label=label)
    assert r["days"][0]["topk_base"] == alone["days"][0]["topk_base"] != r["days"][0]["topk_candidate"]


def test_narrow_pool_and_shared_gaps_are_disclosed(tmp_path, monkeypatch):
    codes = [f"SH60{i:04d}" for i in range(20)]
    cfg = _scoped(tmp_path, codes)
    _labels(monkeypatch, _pred(CAL, codes, 9)["score"])
    days = CAL[:12]
    a = _pred(days, codes, 1)
    narrow = ec.compare_on_common_sample(cfg, a, _pred(days, codes[:8], 2), lookback_days=12)
    assert narrow["status"] == "pending" and narrow["coverage"]["challenger_of_expected"] == pytest.approx(0.4)
    kept = [d for d in days if d != CAL[5]]
    gap = ec.compare_on_common_sample(cfg, _pred(kept, codes, 1), _pred(kept, codes, 2), lookback_days=12,
                                      min_days=10, min_coverage=0.5)
    assert gap["coverage"]["missing_sessions"] == [CAL[5]]
    row = next(x for x in gap["days"] if x["session"] == CAL[5])
    assert row["expected"] == 20 and "base_missing_day" in row["reason_codes"]
    assert gap["sessions"]["ic_valid"] == 11 and gap["sessions"]["lost"] == 1


def test_label_failure_and_short_long_windows_stay_pending(tmp_path, monkeypatch):
    from app.services.production import evaluate, evolve

    codes = [f"SH60{i:04d}" for i in range(12)]
    cfg = _scoped(tmp_path, codes)
    a, b = _pred(CAL, codes, 1), _pred(CAL, codes, 2)
    label = _pred(CAL, codes, 3)["score"].copy()
    label[label.index.get_level_values(0) < pd.Timestamp(CAL[-15])] = 0.0
    _labels(monkeypatch, label)
    out = ec.compare_on_common_sample(cfg, a, b, lookback_days=40, min_days=40)
    assert out["reason"] == "insufficient_sample:10_valid_days_need_40"
    assert out["sessions"]["reasons"]["label_constant"] == 30
    g = evolve.gate_pair(cfg, a, b, {"lookback_days": 10, "long_lookback_days": 40})
    assert not g["promote"] and g["reason"] == "pending:long_window_missing"

    def boom(*_):
        raise OSError("provider down")

    monkeypatch.setattr(evaluate, "_label_frame", boom)
    down = ec.compare_on_common_sample(cfg, a, b, lookback_days=10)
    assert down["retryable"] and down["reason"].startswith("labels_unavailable")


def test_unknown_membership_is_only_an_observed_cross_section(tmp_path, monkeypatch):
    codes = [f"SH60{i:04d}" for i in range(12)]
    cfg = {**_cfg(tmp_path), "market": {"instruments": "csi300"}}
    _labels(monkeypatch, _pred(CAL, codes, 3)["score"])
    out = ec.compare_on_common_sample(cfg, _pred(CAL, codes, 1), _pred(CAL, codes, 2), lookback_days=10)
    assert out["scope"]["basis"] == "observed_cross_section" and out["scope"]["membership"] == "unknown"


def test_stored_weights_outside_bounds_are_reported():
    w = {"a": 0.534718, "b": 0.165282, "c": 0.1, "d": 0.1, "e": 0.1}
    assert ec.check_weights(w, min_weight=0.05, max_weight=0.35) == ["out_of_bounds"]
