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
        series = {"close": close, "volume": rng.uniform(1e5, 1e6, len(CAL)), "factor": np.ones(len(CAL))}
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


def _train_dir(model_dir: Path, *, stateful: bool = True):
    from qlib.contrib.model.linear import LinearModel

    from app.services.production.datasets import predict_to_frame

    dataset = _dataset(CAL[TRAIN_END_IDX], stateful=stateful)
    model = LinearModel(estimator="ols")
    model.fit(dataset)
    pred = predict_to_frame(model, dataset)
    model_dir.mkdir(parents=True)
    with (model_dir / "linear.pkl").open("wb") as f:
        pickle.dump(model, f)
    schema = fs.feature_schema(dataset.handler)
    n = fs.check_member_schema("linear", model, schema)
    built = {"handler_class": "DataHandlerLP", "instruments": "all",
             "segments": {k: list(v) for k, v in dataset.segments.items()}}
    manifest = fs.write_manifest(
        model_dir, dataset=dataset, member_features={"linear": n}, kind="Synthetic", built=built,
        label={"expression": LABEL}, ensemble={"norm": "zscore", "ema_span": 1, "weights": {"linear": 1.0}},
        run_id="r1",
    )
    return dataset, model, pred, manifest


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
    monkeypatch.setattr(online, "filter_pred_tradeable", lambda pred, cfg: pred)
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
    monkeypatch.setattr(online, "filter_pred_tradeable", lambda pred, cfg: pred)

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
    monkeypatch.setattr(online, "filter_pred_tradeable", lambda pred, cfg: pred)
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
