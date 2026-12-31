from __future__ import annotations

import json
import pickle
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.services.production import fitted_state as fs
from app.services.production import online
from app.services.production import universe
from app.services.production.train_ensemble import combine_ensemble

CAL = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-01-02", "2023-12-29")]
TRAIN_END_IDX = len(CAL) - 6
CODES = [f"SH60{i:04d}" for i in range(12)]
FEATURES = (["$close / Ref($close, 1) - 1", "Mean($close, 5) / $close", "$volume / Mean($volume, 10)"],
            ["R1", "MA5", "VR10"])
LABEL = "Ref($close, -2) / Ref($close, -1) - 1"
SEGMENTS = {"train": ("2023-01-02", "2023-06-30"), "valid": ("2023-07-10", "2023-09-29"),
            "test": ("2023-10-09", CAL[TRAIN_END_IDX])}


def _write_provider(root: Path) -> Path:
    rng = np.random.default_rng(7)
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("\n".join(CAL) + "\n", encoding="utf-8")
    (root / "instruments").mkdir()
    (root / "instruments" / "all.txt").write_text(
        "".join(f"{c}\t{CAL[0]}\t{CAL[-1]}\n" for c in CODES), encoding="utf-8"
    )
    for code in CODES:
        d = root / "features" / code.lower()
        d.mkdir(parents=True)
        close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, len(CAL))))
        series = {"close": close, "open": close * 0.99, "high": close * 1.01, "low": close * 0.98,
                  "vwap": close, "volume": rng.uniform(1e5, 1e6, len(CAL)), "factor": np.ones(len(CAL))}
        for field, vals in series.items():
            np.concatenate([[0.0], vals]).astype("<f4").tofile(d / f"{field}.day.bin")
    return root


@pytest.fixture()
def provider(tmp_path):
    import qlib
    from qlib.constant import REG_CN

    root = _write_provider(tmp_path / "cn_data")
    qlib.init(provider_uri=str(root), region=REG_CN, kernels=1)
    return root


def _dataset(end: str, *, stateful: bool = True):
    from qlib.data.dataset import DatasetH
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.data.dataset.processor import DropnaLabel, Fillna, ZScoreNorm

    infer = [Fillna(fields_group="feature")]
    if stateful:
        infer.insert(0, ZScoreNorm(fit_start_time=SEGMENTS["train"][0], fit_end_time=SEGMENTS["train"][1],
                                   fields_group="feature"))
    handler = DataHandlerLP(
        instruments="all",
        start_time=CAL[0],
        end_time=end,
        data_loader={"class": "QlibDataLoader",
                     "kwargs": {"config": {"feature": FEATURES, "label": ([LABEL], ["LABEL0"])}}},
        infer_processors=infer,
        learn_processors=[DropnaLabel()],
    )
    return DatasetH(handler=handler, segments={**SEGMENTS, "test": (SEGMENTS["test"][0], end)})


def _train_dir(model_dir: Path, *, stateful: bool = True, names=("linear",)):
    from qlib.contrib.model.linear import LinearModel

    from app.services.production.datasets import predict_to_frame

    dataset = _dataset(CAL[TRAIN_END_IDX], stateful=stateful)
    model_dir.mkdir(parents=True)
    schema = fs.feature_schema(dataset.handler)
    widths = {}
    for i, name in enumerate(names):
        model = LinearModel(estimator="ridge", alpha=0.1 * (i + 1)) if i else LinearModel(estimator="ols")
        model.fit(dataset)
        with (model_dir / f"{name}.pkl").open("wb") as f:
            pickle.dump(model, f)
        widths[name] = fs.check_member_schema(name, model, schema)
        if i == 0:
            first, pred = model, predict_to_frame(model, dataset)
    built = {"handler_class": "DataHandlerLP", "instruments": "all",
             "segments": {k: list(v) for k, v in dataset.segments.items()}}
    manifest = fs.write_manifest(
        model_dir, dataset=dataset, member_features=widths, kind="Synthetic", built=built,
        label={"expression": LABEL},
        ensemble={"norm": "zscore", "ema_span": 1, "weights": {n: 1.0 / len(names) for n in names}},
        run_id="r1",
    )
    return dataset, first, pred, manifest


def test_restored_state_matches_training_and_new_sessions_do_not_refit(provider, tmp_path, monkeypatch):
    from qlib.data.dataset.processor import ZScoreNorm

    dataset, _, train_pred, manifest = _train_dir(tmp_path / "models")
    fitted_norm = dataset.handler.infer_processors[0]
    assert manifest["stateful_infer_processors"] == ["ZScoreNorm"]

    def _no_refit(self, df=None):
        raise AssertionError("processor re-fitted during restore")

    monkeypatch.setattr(ZScoreNorm, "fit", _no_refit)

    restored = fs.load_fitted_dataset(tmp_path / "models", manifest, start=SEGMENTS["test"][0], end=CAL[-1])
    norm = restored.handler.infer_processors[0]
    np.testing.assert_array_equal(norm.mean_train, fitted_norm.mean_train)
    np.testing.assert_array_equal(norm.std_train, fitted_norm.std_train)

    model = fs.load_members(tmp_path / "models", manifest)["linear"]
    from app.services.production.datasets import predict_to_frame

    pred = predict_to_frame(model, restored)
    assert pred.index.get_level_values("datetime").max() == pd.Timestamp(CAL[-1])
    old = pred.loc[train_pred.index]
    np.testing.assert_allclose(old["score"].to_numpy(), train_pred["score"].to_numpy(), rtol=1e-6, atol=1e-9)


def test_stateless_inference_has_no_stateful_processors(provider, tmp_path):
    from qlib.contrib.data.handler import Alpha158

    *_, manifest = _train_dir(tmp_path / "models", stateful=False)
    assert manifest["stateful_infer_processors"] == []
    h = Alpha158(instruments="all", start_time=CAL[0], end_time=CAL[40], fit_start_time=CAL[0], fit_end_time=CAL[20])
    assert fs.stateful_infer_processors(h) == []


def test_member_integrity_failures_block_loading(provider, tmp_path):
    model_dir = tmp_path / "models"
    *_, manifest = _train_dir(model_dir)

    (model_dir / "stray.pkl").write_bytes(pickle.dumps("x"))
    with pytest.raises(fs.FittedStateError, match="not in manifest"):
        fs.load_members(model_dir, manifest)
    (model_dir / "stray.pkl").unlink()

    raw = (model_dir / "linear.pkl").read_bytes()
    (model_dir / "linear.pkl").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(fs.FittedStateError, match="sha256 mismatch"):
        fs.load_members(model_dir, manifest)
    (model_dir / "linear.pkl").write_bytes(raw)

    bad = json.loads(json.dumps(manifest))
    bad["feature_schema"]["sha256"] = "0" * 64
    with pytest.raises(fs.FittedStateError, match="feature schema"):
        fs.load_fitted_dataset(model_dir, bad, start=SEGMENTS["test"][0], end=CAL[-1])


def test_member_width_must_match_schema():
    model = types.SimpleNamespace(coef_=np.zeros(4))
    with pytest.raises(fs.FittedStateError, match="expects 4 features"):
        fs.check_member_schema("m", model, {"names": ["a", "b", "c"]})
    booster = types.SimpleNamespace(model=types.SimpleNamespace(num_feature=lambda: 3))
    assert fs.check_member_schema("lgb", booster, {"names": ["a", "b", "c"]}) == 3
    de = types.SimpleNamespace(sub_features=[pd.Index(["a", "zz"])])
    with pytest.raises(fs.FittedStateError, match="sub_features"):
        fs.check_member_schema("de", de, {"names": ["a", "b"]})


def _online_cfg(tmp_path: Path, provider: Path) -> dict:
    return {
        "paths": {"provider_uri": str(provider), "signal_dir": str(tmp_path / "signals"),
                  "state_dir": str(tmp_path / "state")},
        "label": {"expression": LABEL, "name": "RET2"},
        "segments": {"train": list(SEGMENTS["train"]), "valid": list(SEGMENTS["valid"]),
                     "test_start": SEGMENTS["test"][0]},
        "market": {"instruments": "all"},
        "ensemble": {"norm": "zscore", "ema_span": 1},
    }


def _live_files(signals: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in signals.iterdir() if p.is_file()}


def test_update_online_pred_uses_pinned_state(provider, tmp_path, monkeypatch):
    cfg = _online_cfg(tmp_path, provider)
    signals = Path(cfg["paths"]["signal_dir"])
    _train_dir(signals / "models")
    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)
    monkeypatch.setattr(online, "build_handler_dataset", lambda *a, **k: pytest.fail("must not rebuild"))

    meta = online.update_online_pred(cfg)

    assert meta["fitted_state"]["mode"] == "pinned"
    assert meta["asof"] == CAL[-1] and meta["models"] == ["linear"]
    assert meta["ensemble_weights"] == {"linear": 1.0}


def test_update_online_pred_fails_closed_on_corrupt_member(provider, tmp_path, monkeypatch):
    cfg = _online_cfg(tmp_path, provider)
    signals = Path(cfg["paths"]["signal_dir"])
    _train_dir(signals / "models")
    (signals / "pred_latest.pkl").write_bytes(pickle.dumps("live"))
    (signals / "pred_latest.meta.json").write_text(json.dumps({"asof": "old"}), encoding="utf-8")
    (signals / "models" / "linear.pkl").write_bytes(pickle.dumps("tampered"))
    before = _live_files(signals)
    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)

    with pytest.raises(fs.FittedStateError):
        online.update_online_pred(cfg)
    assert _live_files(signals) == before


def _legacy(tmp_path: Path, provider: Path, monkeypatch, *, stateful: bool, weights=None):
    cfg = _online_cfg(tmp_path, provider)
    signals = Path(cfg["paths"]["signal_dir"])
    _train_dir(tmp_path / "trained", stateful=stateful)
    (signals / "models").mkdir(parents=True)
    (signals / "models" / "linear.pkl").write_bytes((tmp_path / "trained" / "linear.pkl").read_bytes())
    (signals / "pred_latest.meta.json").write_text(
        json.dumps({"asof": "old", "ensemble_weights": weights}), encoding="utf-8"
    )
    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)
    monkeypatch.setattr(online, "build_handler_dataset",
                        lambda cfg, end, **k: {"dataset": _dataset(end, stateful=stateful), "extra_features": []})
    return cfg, signals


def test_legacy_dir_with_stateful_processors_is_refused(provider, tmp_path, monkeypatch):
    cfg, signals = _legacy(tmp_path, provider, monkeypatch, stateful=True)
    before = _live_files(signals)
    with pytest.raises(fs.FittedStateError, match="no saved fitted state"):
        online.update_online_pred(cfg)
    assert _live_files(signals) == before


def test_legacy_stateless_dir_runs_but_is_marked_unpinned(provider, tmp_path, monkeypatch):
    cfg, _ = _legacy(tmp_path, provider, monkeypatch, stateful=False)
    meta = online.update_online_pred(cfg)
    assert meta["fitted_state"]["mode"] == "legacy_unpinned"


def test_weights_for_missing_member_refuse_to_reweight(provider, tmp_path, monkeypatch):
    cfg, signals = _legacy(tmp_path, provider, monkeypatch, stateful=False,
                           weights={"linear": 0.5, "lightgbm": 0.5})
    before = _live_files(signals)
    with pytest.raises(fs.FittedStateError, match="refuse to re-weight"):
        online.update_online_pred(cfg)
    assert _live_files(signals) == before


def test_ema_does_not_carry_scores_for_instruments_missing_today():
    idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2026-01-05"), c) for c in ("A", "B", "C")]
        + [(pd.Timestamp("2026-01-06"), c) for c in ("A", "B")],
        names=["datetime", "instrument"],
    )
    pred = pd.DataFrame({"score": [1.0, 2.0, 3.0, 2.0, 1.0]}, index=idx)
    out = combine_ensemble({"m": pred}, norm="zscore", ema_span=3)
    day2 = out.xs(pd.Timestamp("2026-01-06"), level="datetime")
    assert sorted(day2.index) == ["A", "B"]
    assert day2["score"].notna().all()


def test_live_blend_prefers_meta_weights_only_for_the_same_fit():
    pinned = {"norm": "zscore", "ema_span": 1, "weights": {"a": 0.5, "b": 0.5}}
    fitted = {"mode": "pinned", "fingerprint": "F1", "members_digest": "M1"}
    adapted = {"fitted_state": {"fingerprint": "F1", "members_digest": "M1"},
               "ensemble_weights": {"a": 0.9, "b": 0.1}}
    cfg = {"ensemble": {}}
    assert online.live_blend(cfg, adapted, fitted, pinned, ["a", "b"])[2] == {"a": 0.9, "b": 0.1}
    for stale in ({"fingerprint": "OLD", "members_digest": "M1"}, {"fingerprint": "F1", "members_digest": "M0"},
                  {"fingerprint": "F1"}):
        other = {**adapted, "fitted_state": stale}
        assert online.live_blend(cfg, other, fitted, pinned, ["a", "b"])[2] == pinned["weights"]
    no_weights = {"fitted_state": {"fingerprint": "F1", "members_digest": "M1"}}
    assert online.live_blend(cfg, no_weights, fitted, pinned, ["a", "b"])[2] == pinned["weights"]
    legacy = {"ensemble_weights": {"a": 0.7, "b": 0.3}}
    assert online.live_blend(cfg, legacy, {"mode": "legacy_unpinned"}, None, ["a", "b"])[2] == {"a": 0.7, "b": 0.3}
    with pytest.raises(fs.FittedStateError, match="refuse to re-weight"):
        online.live_blend(cfg, adapted, fitted, pinned, ["a", "b", "c"])


def _adapt_env(tmp_path, provider, monkeypatch, *, fail_eval_for: int | None = None):
    from app.services.production import evolve

    cfg = {**_online_cfg(tmp_path, provider), "evolve": {"enabled": True}}
    cfg["ensemble"] = {**cfg["ensemble"], "min_model_weight": 0.05, "max_model_weight": 0.9}
    signals = Path(cfg["paths"]["signal_dir"])
    Path(cfg["paths"]["state_dir"]).mkdir(parents=True)
    _train_dir(signals / "models", names=("linear", "ridge"))
    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)
    monkeypatch.setattr(evolve, "ensure_qlib", lambda cfg: None)
    monkeypatch.setattr(evolve, "_verdict", lambda *a, **k: (True, "test"))
    calls = {"n": 0, "windows": []}

    def _eval(cfg, pred, start=None, end=None, **_k):
        calls["n"] += 1
        calls["windows"].append((start, end))
        if fail_eval_for is not None and calls["n"] == fail_eval_for:
            raise RuntimeError("eval boom")
        return {"ic_main_board": {"ic_mean": 0.05, "icir": 1.0 if calls["n"] == 1 else 0.2}}

    from app.services.production import evaluate as evaluate_mod

    monkeypatch.setattr(evolve, "evaluate_pred_frame", _eval)
    monkeypatch.setattr(evaluate_mod, "evaluate_pred_frame", _eval)
    cfg["calls"] = calls
    online.update_online_pred(cfg)
    return evolve, cfg, signals


def test_adapted_weights_cover_all_members_and_survive_next_online_update(provider, tmp_path, monkeypatch):
    from app.services.production import candidates, publication

    ahead = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(CAL[0], periods=len(CAL) + 40)]
    (provider / "calendars" / "day_future.txt").write_text("\n".join(ahead))
    monkeypatch.setattr(candidates, "_now", lambda: f"{CAL[-1]} 21:00:00")
    monkeypatch.setattr(publication, "clock", lambda: f"{CAL[-1]} 21:00:00")
    evolve, cfg, signals = _adapt_env(tmp_path, provider, monkeypatch)
    cfg["evolution"] = {"long_lookback_days": 30, "promotion": {"min_forward_days": 10, "min_label_coverage": 0.9, "min_weeks": 1,
                                      "min_net_gain": 0.0, "max_drawdown_worsening": 0.0}}
    out = evolve.adapt_ensemble_weights(cfg)
    assert out["decision"] == "shadowed" and out["promote"] is False
    sel, val = out["selection_window"], out["validation_window"]
    assert sel["end"] < val["start"] and out["purge_sessions"] >= 2
    assert all(end <= sel["end"] for _, end in cfg["calls"]["windows"][:2])
    assert all(start >= val["start"] for start, _ in cfg["calls"]["windows"][2:])
    adapted = out["weights"]
    assert set(adapted) == {"linear", "ridge"} and adapted["linear"] > adapted["ridge"]
    assert publication.read_current_meta(cfg)["ensemble_weights"] != adapted
    c = candidates.active(cfg)
    import qlib
    from qlib.constant import REG_CN

    import evidence_double
    from app.services.production import evaluate as evaluate_mod

    # Extend the provider and walk the real forward lifecycle; only metrics and the replay are doubles.
    more = ahead[len(CAL):]
    for b in (provider / "features").rglob("*.bin"):
        v = np.fromfile(b, dtype="<f4")
        np.concatenate([v, v[-len(more) - 1:-1]]).astype("<f4").tofile(b)
    (provider / "instruments" / "all.txt").write_text("".join(f"{x}\t{CAL[0]}\t{ahead[-1]}\n" for x in CODES))
    monkeypatch.setenv("STUDIO_QLIB_KERNELS", "1")
    monkeypatch.setattr(evaluate_mod, "evaluate_pred_frame", evaluate_mod._REAL_EVALUATE)
    evidence_double.install(monkeypatch, lambda base, cand: (0.02, 0.08))
    side = {"ledger": [], "closing_corporate_actions": [], "nav": pd.Series([1.0], index=pd.to_datetime([CAL[-1]]))}
    inputs = evidence_double.weekly_inputs({"market": "m"})

    def weekly(cfg, base, other, start, end, **kw):
        row = {"n_weeks": 2, "net_gain": 0.01, "drawdown_worsening": 0.0}
        return {"frozen_exposure": row, "dynamic_exposure": row, "evidence_mode": "strict", "inputs": inputs,
                "details": candidates.save_weekly_details(kw["detail_dir"], {
                    m: {"base": side, "other": side} for m in ("frozen_exposure", "dynamic_exposure")})}

    monkeypatch.setattr(candidates, "weekly_comparison", weekly)
    monkeypatch.setattr(candidates, "weekly_inputs_now", lambda *a, **k: inputs)
    now = {"t": f"{CAL[-1]} 21:00:00"}
    monkeypatch.setattr(candidates, "_now", lambda: now["t"])
    monkeypatch.setattr(publication, "clock", lambda: now["t"])
    for k in range(len(CAL) + 1, len(ahead)):
        now["t"] = f"{ahead[k - 1]} 21:00:00"
        (provider / "calendars" / "day.txt").write_text("\n".join(ahead[:k]) + "\n")
        qlib.init(provider_uri=str(provider), region=REG_CN, kernels=1)
        online.update_online_pred(cfg)
        step = candidates.advance(cfg)
        if step["status"] != "shadow":
            break
    assert step["status"] == "awaiting_approval", step.get("reason")
    evidence_double.approve(cfg, c["candidate_id"], approver="tester")
    meta = json.loads((signals / "pred_latest.meta.json").read_text())
    assert meta["fitted_state"]["mode"] == "pinned" and meta["ensemble_weights"] == adapted

    again = online.update_online_pred(cfg)
    assert again["ensemble_weights"] == adapted


def test_adapt_skips_when_a_member_cannot_be_evaluated(provider, tmp_path, monkeypatch):
    evolve, cfg, signals = _adapt_env(tmp_path, provider, monkeypatch, fail_eval_for=2)
    before = _live_files(signals)
    out = evolve.adapt_ensemble_weights(cfg)
    assert out["skipped"] and out["reason"] == "incomplete_model_ics"
    assert _live_files(signals) == before


def test_pinned_live_meta_refuses_legacy_fallback_when_manifest_missing(provider, tmp_path, monkeypatch):
    cfg, signals = _legacy(tmp_path, provider, monkeypatch, stateful=False)
    (signals / "pred_latest.meta.json").write_text(
        json.dumps({"asof": "old", "fitted_state": {"mode": "pinned"}}), encoding="utf-8"
    )
    before = _live_files(signals)
    with pytest.raises(fs.FittedStateError, match="no manifest"):
        online.update_online_pred(cfg)
    assert _live_files(signals) == before


def test_alpha158_promoted_round_trip_keeps_extra_features(provider, tmp_path):
    from qlib.data.dataset import DatasetH

    from app.services.production.handlers import Alpha158Promoted

    extra = [{"name": "X1", "expression": "$volume / Mean($volume, 5)"}]
    h = Alpha158Promoted(instruments="all", start_time=CAL[0], end_time=CAL[120], fit_start_time=CAL[0],
                         fit_end_time=CAL[60], label=([LABEL], ["LABEL0"]), extra_features=extra)
    ds = DatasetH(handler=h, segments={"train": (CAL[0], CAL[60]), "test": (CAL[80], CAL[120])})
    restored = pickle.loads(fs.dump_fitted_dataset(ds))
    assert restored.handler.get_feature_config()[1][-1] == "X1"
    assert fs.feature_schema(restored.handler) == fs.feature_schema(h)
    assert fs.fitted_fingerprint(restored) == fs.fitted_fingerprint(ds)


def test_ddgda_meta_train_cutoff_keeps_labels_before_test_start():
    from app.services.production.dynamic_bench import meta_train_cutoff

    cut = meta_train_cutoff(CAL, CAL[100], max_future=5)
    assert cut == CAL[95]
    # MetaDatasetDS keeps a task in meta-train iff test_end < cut; the latest such end + L < test start.
    assert CAL.index(cut) - 1 + 5 < 100
    assert meta_train_cutoff(CAL, 0.62, max_future=5) == 0.62


W = {"a": 0.9, "b": 0.1}
D1, D2 = pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-06")


def _frame(vals, day=D1):
    idx = pd.MultiIndex.from_product([[day], [f"SH6000{i:02d}" for i in range(len(vals))]],
                                     names=["datetime", "instrument"])
    return pd.DataFrame({"score": np.asarray(vals, float)}, index=idx)


@pytest.mark.parametrize("bad,why", [(np.full(5, np.nan), "no_finite_scores"), ([1.0] * 5, "constant_cross_section")])
@pytest.mark.parametrize("norm", ["zscore", "rank_gauss"])
def test_unusable_member_cross_section_fails(bad, why, norm):
    from app.services.production.train_ensemble import EnsembleError

    a = pd.concat([_frame(range(5)), _frame(bad, D2)])
    b = pd.concat([_frame(range(5)), _frame(range(5), D2)])
    with pytest.raises(EnsembleError, match=why):
        combine_ensemble({"a": a, "b": b}, weights=W, norm=norm)


def test_infinite_normalized_value_fails(monkeypatch):
    from app.services.production import train_ensemble as te

    orig = te._normalize_score_matrix

    def broken(m, n):
        out = orig(m, n)
        out.iloc[0, 0] = np.inf
        return out

    monkeypatch.setattr(te, "_normalize_score_matrix", broken)
    with pytest.raises(te.EnsembleError, match="invalid_normalized"):
        te.combine_ensemble({"a": _frame(range(5)), "b": _frame(range(5))}, weights=W)


def test_partial_member_scores_only_the_intersection():
    a = _frame([0, 1, 2, 3, np.nan])
    b = _frame([0, 1, 2, 3, 9])
    diag = {}
    out = combine_ensemble({"a": a, "b": b, "z": _frame([np.nan] * 5)}, weights={**W, "z": 0.0}, diagnostics=diag)
    assert "SH600004" not in out.index.get_level_values("instrument") and len(out) == 4
    assert diag["members"]["a"]["last_finite_raw"] == 4 and diag["members"]["b"]["last_finite_normalized"] == 5
    assert (diag["union"], diag["intersection"], diag["coverage_loss"]) == (5, 4, 1)
    assert diag["effective_weight_min"] == pytest.approx(0.1) and diag["zero_weight"] == ["z"]


def test_missing_weighted_member_is_refused():
    from app.services.production.train_ensemble import EnsembleError

    with pytest.raises(EnsembleError, match="refuse to re-weight"):
        combine_ensemble({"b": _frame(range(5))}, weights=W)


def test_incremental_ema_matches_full_replay():
    from app.services.production.train_ensemble import EnsembleError, blend_id, ema_extend

    rng = np.random.default_rng(1)
    m = pd.DataFrame(rng.normal(size=(12, 6)), index=pd.bdate_range("2026-01-05", periods=12))
    m.iloc[4, 0] = np.nan
    ref = m.ewm(span=3, min_periods=1).mean().where(m.notna())
    ident = blend_id(W, "zscore", 3, "2026-01-05")
    head, st = ema_extend(None, m.iloc[:7], identity=ident, span=3)
    tail, _ = ema_extend(st, m.iloc[7:], identity=ident, span=3)
    np.testing.assert_allclose(pd.concat([head, tail]).to_numpy(), ref.to_numpy(), equal_nan=True)
    with pytest.raises(EnsembleError, match="another blend"):
        ema_extend(st, m.iloc[7:], identity=blend_id({"a": 0.5, "b": 0.5}, "zscore", 3, "2026-01-05"), span=3)


def test_failed_blend_keeps_live_release(provider, tmp_path, monkeypatch):
    from app.services.production import publication as pub

    cfg = _online_cfg(tmp_path, provider)
    signals = Path(cfg["paths"]["signal_dir"])
    _train_dir(signals / "models", names=("linear", "ridge"))
    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)
    meta = online.update_online_pred(cfg)
    assert meta["blend"]["coverage_gate"] == "complete" and meta["execution_scope"]["membership"] == "verified"
    assert meta["member_drift"]["session"] == CAL[-1] and meta["input_data_version"] == pub.data_version(cfg)
    drift = meta["member_drift"]
    assert "rolling_ic_error" not in drift and drift["rolling_ic_window"][1] == CAL[-3]
    assert all(m["rolling_ic"]["n_days"] > 0 for m in drift["members"].values())
    Path(cfg["paths"]["state_dir"]).mkdir(exist_ok=True)
    before = _live_files(signals)
    models = {p.name: p.read_bytes() for p in (signals / "models").iterdir()}
    orig = online._predict_live_members

    def spoil(fn):
        def run(*a):
            pm, *rest = orig(*a)
            pm = {**pm, "linear": pm["linear"].copy()}
            fn(pm["linear"])
            return (pm, *rest)
        return run

    def nan_all(f):
        f.loc[(pd.Timestamp(CAL[-1]), slice(None)), "score"] = np.nan

    def nan_one(f):
        f.loc[(pd.Timestamp(CAL[-1]), CODES[0]), "score"] = np.nan

    monkeypatch.setattr(online, "_predict_live_members", spoil(nan_all))
    out = online.run_online_step(cfg)
    assert not out["ok"] and out["status"] == "model_invalid" and "no_finite_scores" in out["error"]
    monkeypatch.setattr(online, "_predict_live_members", spoil(nan_one))
    out = online.run_online_step(cfg)
    assert "diagnostic only" in out["error"]
    assert _live_files(signals) == before
    assert {p.name: p.read_bytes() for p in (signals / "models").iterdir()} == models
    cfg["ensemble"]["min_member_coverage"] = 0.9
    cfg["ensemble"]["min_pool_coverage"] = 0.9
    assert online.update_online_pred(cfg)["blend"]["coverage_loss"] == 1


def _pool_frame(day, codes, seed=0):
    idx = pd.MultiIndex.from_product([[pd.Timestamp(day)], list(codes)], names=["datetime", "instrument"])
    return pd.DataFrame({"score": np.random.default_rng(seed).normal(size=len(idx))}, index=idx)


def _pool_cfg(tmp_path, codes, *, pool_floor=0.90, member_floor=0.95):
    root = tmp_path / "cn"
    (root / "calendars").mkdir(parents=True)
    (root / "instruments").mkdir()
    day = "2026-12-29"
    (root / "calendars" / "day.txt").write_text(day + "\n")
    (root / "instruments" / "csi800.txt").write_text("".join(f"{c}\t{day}\t{day}\n" for c in codes))
    for k in ("signal_dir", "state_dir"):
        (tmp_path / k).mkdir(exist_ok=True)
    ens = {"norm": "rank_gauss", "ema_span": 2}
    if member_floor is not None:
        ens["min_member_coverage"] = member_floor
    if pool_floor is not None:
        ens["min_pool_coverage"] = pool_floor
    return {"paths": {"provider_uri": str(root), "signal_dir": str(tmp_path / "signal_dir"),
                      "state_dir": str(tmp_path / "state_dir")},
            "market": {"instruments": "csi800", "execution_instruments": "csi800"},
            "ensemble": ens}, day


def test_identical_member_gaps_cannot_publish_below_pool_coverage(tmp_path):
    from app.services.production import publication as pub
    from app.services.production.fitted_state import FittedStateError
    from app.services.production.universe import ExecutionScope

    codes = [f"SH60{i:04d}" for i in range(12)]
    cfg, day = _pool_cfg(tmp_path, codes)
    kept = codes[:4]
    pred_map = {"a": _pool_frame(day, kept, 1), "b": _pool_frame(day, kept, 2)}
    scope = ExecutionScope.from_cfg(cfg, tradeable_only=False)
    blend: dict = {}
    out = combine_ensemble(pred_map, weights={"a": 0.5, "b": 0.5}, norm="rank_gauss", ema_span=2,
                           diagnostics=blend, scope=scope)
    assert blend["intersection"] == blend["union"] == 4
    assert blend["expected"] == 12 and blend["pool_coverage"] == pytest.approx(1 / 3)
    assert blend["coverage"] == 1.0 and not blend["coverage_loss"]
    with pytest.raises(FittedStateError, match="pool"):
        online._check_coverage(cfg, blend)
    before = pub.current_release_id(cfg)
    with pytest.raises(pub.PublishError, match="pool|coverage"):
        pub.publish_release(cfg, out, {"execution_scope": ExecutionScope.from_cfg(cfg).describe()},
                            producer="online_update")
    assert pub.current_release_id(cfg) == before


def test_pool_coverage_thresholds_and_board_gap(tmp_path):
    from app.services.production.fitted_state import FittedStateError
    from app.services.production.universe import ExecutionScope

    main = [f"SH60{i:04d}" for i in range(10)]
    chi = [f"SZ30000{i}" for i in range(10)]
    codes = [*main, *chi]
    cfg, day = _pool_cfg(tmp_path, codes)
    scope = ExecutionScope.from_cfg(cfg, tradeable_only=False)

    def gate(kept):
        pred = _pool_frame(day, kept, 3)
        blend: dict = {}
        combine_ensemble({"a": pred, "b": pred.copy()}, weights={"a": 0.5, "b": 0.5},
                         norm="rank_gauss", ema_span=2, diagnostics=blend, scope=scope)
        return blend

    nine = gate(main[:9] + chi)
    assert nine["board"]["coverage"] == pytest.approx(0.9)
    online._check_coverage(cfg, dict(nine))
    eight = gate(main[:8] + chi)
    with pytest.raises(FittedStateError, match="board|pool"):
        online._check_coverage(cfg, dict(eight))
    full_ok_board_low = gate(main[:8] + chi[:10])
    assert full_ok_board_low["pool"]["coverage"] == pytest.approx(0.9)
    assert full_ok_board_low["board"]["coverage"] == pytest.approx(0.8)
    with pytest.raises(FittedStateError, match="board"):
        online._check_coverage(cfg, dict(full_ok_board_low))


def test_pool_coverage_undefined_is_diagnostic_and_empty_pool_errors(tmp_path):
    from app.services.production.fitted_state import FittedStateError
    from app.services.production.universe import ExecutionScope

    codes = [f"SH60{i:04d}" for i in range(10)]
    cfg, day = _pool_cfg(tmp_path, codes, pool_floor=None)
    scope = ExecutionScope.from_cfg(cfg, tradeable_only=False)
    blend: dict = {}
    combine_ensemble({"a": _pool_frame(day, codes[:9], 4), "b": _pool_frame(day, codes[:9], 5)},
                     weights={"a": 0.5, "b": 0.5}, norm="rank_gauss", ema_span=2,
                     diagnostics=blend, scope=scope)
    with pytest.raises(FittedStateError, match="diagnostic only"):
        online._check_coverage(cfg, blend)
    empty: dict = {}
    Path(cfg["paths"]["provider_uri"], "instruments", "csi800.txt").write_text("")
    empty_scope = ExecutionScope.from_cfg(cfg, tradeable_only=False)
    with pytest.raises((FittedStateError, ValueError), match="empty|no scores|unusable|no member cross-section"):
        combine_ensemble({"a": _pool_frame(day, codes, 1), "b": _pool_frame(day, codes, 2)},
                         weights={"a": 0.5, "b": 0.5}, diagnostics=empty, scope=empty_scope)


def test_admission_and_frozen_features_gate_online(provider, tmp_path, monkeypatch):
    from app.services.production import admission

    cfg = _online_cfg(tmp_path, provider)
    Path(cfg["paths"]["state_dir"]).mkdir()
    signals = Path(cfg["paths"]["signal_dir"])
    _train_dir(signals / "models")
    monkeypatch.setattr(admission, "holdings", lambda: None)
    cfg["data"] = {"require_admission": True, "contract": str(tmp_path / "none.json")}
    out = online.run_online_step(cfg)
    assert out["status"] == "data_blocked" and "unknown_baseline" in out["error"]
    cfg["data"]["require_admission"] = False
    man = fs.read_manifest(signals / "models")
    man["extra_feature_exprs"] = {"x": "Mean($amount, 5)"}
    (signals / "models" / fs.MANIFEST).write_text(json.dumps(man))
    cfg["capabilities"] = {"factor_promote": {"quarantine_fields": ["amount"]}}
    out = online.run_online_step(cfg)
    assert "quarantined_field:$amount" in out["error"]


# -- coverage thresholds are validated before any write --------------------------

BAD_FLOORS = [True, False, float("nan"), float("inf"), float("-inf"), -0.1, 0, 0.0, 1.01, 95, "0.9", "high", "", [0.9]]
FLOOR_KEYS = ["min_member_coverage", "min_pool_coverage"]


def _tree(root: Path) -> dict:
    import hashlib

    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("key", FLOOR_KEYS)
@pytest.mark.parametrize("bad", BAD_FLOORS, ids=repr)
def test_invalid_coverage_threshold_is_refused_everywhere(tmp_path, key, bad):
    import yaml

    from app.services.production import publication as pub
    from app.services.production.config import load_pipeline_config
    from app.services.production.fitted_state import FittedStateError
    from app.services.production.train_ensemble import enforce_coverage

    codes = [f"SH60{i:04d}" for i in range(12)]
    cfg, day = _pool_cfg(tmp_path, codes)
    pub.publish_release(cfg, _pool_frame(day, codes), {}, producer="online_update")
    cfg["ensemble"][key] = bad
    before = _tree(tmp_path)
    swapped = []
    for kept in (codes[:4], codes):
        with pytest.raises(pub.PublishError, match=key):
            pub.check_scores(cfg, _pool_frame(day, kept), {})
        with pytest.raises(pub.PublishError, match=key):
            pub.publish_release(cfg, _pool_frame(day, kept), {}, producer="online_update",
                                pre_commit=lambda: swapped.append(1))
    with pytest.raises(FittedStateError, match=key):
        enforce_coverage(cfg, {"session": day, "union": 12, "intersection": 12, "coverage_loss": 0, "coverage": 1.0})
    assert not swapped and _tree(tmp_path) == before

    f = tmp_path / "pipeline.yaml"
    fresh = {k: str(tmp_path / "fresh" / k) for k in ("signal_dir", "report_dir", "state_dir")}
    f.write_text(yaml.safe_dump({"paths": fresh, "ensemble": {key: bad}}))
    with pytest.raises(ValueError, match=key):
        load_pipeline_config(f)
    assert not (tmp_path / "fresh").exists()


def test_valid_or_absent_thresholds_load_independently(tmp_path):
    import yaml

    from app.services.production import publication as pub
    from app.services.production.config import load_pipeline_config

    f = tmp_path / "pipeline.yaml"
    paths = {k: str(tmp_path / k) for k in ("signal_dir", "report_dir", "state_dir")}
    for ens in ({}, {"min_member_coverage": 0.95}, {"min_pool_coverage": 1}, {"min_pool_coverage": None}):
        f.write_text(yaml.safe_dump({"paths": paths, "ensemble": ens}))
        assert load_pipeline_config(f)["ensemble"] == ens
    codes = [f"SH60{i:04d}" for i in range(10)]
    cfg, day = _pool_cfg(tmp_path, codes, pool_floor=None, member_floor=0.5)
    with pytest.raises(pub.PublishError, match="min_pool_coverage is undefined"):
        pub.check_scores(cfg, _pool_frame(day, codes[:9]), {})
    cfg["ensemble"]["min_pool_coverage"] = 0.9
    pub.check_scores(cfg, _pool_frame(day, codes[:9]), {})
    with pytest.raises(pub.PublishError, match="below ensemble.min_pool_coverage"):
        pub.check_scores(cfg, _pool_frame(day, codes[:8]), {})


def test_board_threshold_applies_at_final_publish(tmp_path):
    from app.services.production import publication as pub

    main = [f"SH60{i:04d}" for i in range(10)]
    chi = [f"SZ30000{i}" for i in range(10)]
    cfg, day = _pool_cfg(tmp_path, [*main, *chi])
    with pytest.raises(pub.PublishError, match="board 8/10"):
        pub.check_scores(cfg, _pool_frame(day, [*main[:8], *chi]), {})


def test_daily_repredict_and_publish_agree_and_failures_change_nothing(provider, tmp_path, monkeypatch):
    from app.services.production import candidates, common
    from app.services.production import publication as pub
    from app.services.production.fitted_state import FittedStateError

    cfg = _online_cfg(tmp_path, provider)
    cfg["ensemble"].update(min_member_coverage=0.8, min_pool_coverage=0.9)
    signals = Path(cfg["paths"]["signal_dir"])
    Path(cfg["paths"]["state_dir"]).mkdir()
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots" / "CURRENT.json").write_text('{"snapshot_id": "s1"}')
    _train_dir(signals / "models", names=("linear", "ridge"))
    monkeypatch.setattr(common, "ensure_qlib", lambda cfg: None)
    monkeypatch.setattr(online, "_drift", lambda *a, **k: {})
    real = online._predict_live_members
    cached = real(cfg, signals / "models", CAL[-1])
    drop = {"n": 0}

    def members(*a):
        pm = {k: v.copy() for k, v in cached[0].items()}
        for v in pm.values():
            for code in CODES[:drop["n"]]:
                v.loc[(pd.Timestamp(CAL[-1]), code), "score"] = np.nan
        return (pm, *cached[1:])

    monkeypatch.setattr(online, "_predict_live_members", members)
    online.update_online_pred(cfg)
    live = pub.open_current(cfg)
    cid = candidates.stage(cfg, live.load(pub.PRED), {"label": cfg["label"], "instruments": "all",
                                                      "ensemble_weights": live.meta["ensemble_weights"]},
                           source="adapt_weights")["candidate_id"]
    c = candidates.open_candidate(cfg, cid)
    state = lambda: (_tree(signals), _tree(tmp_path / "snapshots"))  # noqa: E731
    before = state()

    drop["n"] = 2  # 10/12 < 0.9
    with pytest.raises(FittedStateError, match="pool 10/12"):
        online.update_online_pred(cfg)
    with pytest.raises(FittedStateError, match="pool 10/12"):
        candidates._predict(cfg, c, CAL[-1])
    thin = live.load(pub.PRED).drop([(pd.Timestamp(CAL[-1]), x) for x in CODES[:2]])
    with pytest.raises(pub.PublishError, match="pool 10/12"):
        pub.publish_release(cfg, thin, {}, producer="online_update")
    assert state() == before

    drop["n"] = 1  # 11/12 passes the threshold, identity and admission still apply
    again = candidates._predict(cfg, c, CAL[-1])
    pub.check_scores(cfg, pub._normalize(again), {"expected_session": CAL[-1]})
    with pytest.raises(pub.PublishError, match="computed on"):
        pub.publish_release(cfg, again, {"input_data_version": "dv1-other"}, producer="online_update")
    with pytest.raises(pub.PublishError, match="admission version"):
        pub.publish_release(cfg, again, {"data_admission": {"data_version": "dv1-other"}}, producer="online_update")
    with pytest.raises(pub.PublishError, match="admission"):
        pub.publish_release(cfg, again, {"data_admission": {"status": "blocked", "blocked": ["x"],
                                                            "data_version": pub.data_version(cfg)}},
                            producer="online_update")
    with pytest.raises(pub.PublishError):
        pub.publish_release(cfg, again, {}, producer="online_update", base="someone-else")
    cfg["ensemble"]["min_pool_coverage"] = float("nan")
    with pytest.raises(FittedStateError, match="min_pool_coverage"):
        online.update_online_pred(cfg)
    with pytest.raises(FittedStateError, match="min_pool_coverage"):
        candidates._predict(cfg, c, CAL[-1])
    assert state() == before
    cfg["ensemble"]["min_pool_coverage"] = 0.9
    meta = online.update_online_pred(cfg)
    assert meta["blend"]["pool"]["intersection"] == 11 and meta["blend"]["pool_gate"] == 0.9
