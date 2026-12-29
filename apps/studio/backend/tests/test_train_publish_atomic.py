from __future__ import annotations

import json
import pickle
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import qlib.workflow

from app.services.production import train_ensemble as te

DATES = pd.to_datetime(["2026-12-24", "2026-12-25"])
INSTS = ["SH600000", "SH600001", "SZ000001"]


class _Good:
    tag = "new"

    def __init__(self, **kw):
        self.kw = kw

    def fit(self, dataset):
        pass


class _Bad(_Good):
    def fit(self, dataset):
        raise RuntimeError("boom")


class _FakeHandler:
    def __init__(self):
        self.data_loader = types.SimpleNamespace(fields={"feature": (["$close"], ["f0"])})
        self.infer_processors = []


class _FakeDataset:
    def __init__(self):
        self.handler = _FakeHandler()

    def config(self, **kw):
        pass


class _FakeR:
    @contextmanager
    def start(self, experiment_name=None):
        yield

    def save_objects(self, **kw):
        pass

    def get_recorder(self):
        return types.SimpleNamespace(id="run-test")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    mod = types.ModuleType("fake_models_for_publish_test")
    mod.Good, mod.Bad = _Good, _Bad
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    idx = pd.MultiIndex.from_product([DATES, INSTS], names=["datetime", "instrument"])

    def _pred(model, dataset, segment="test"):
        return pd.DataFrame({"score": np.arange(len(idx), dtype=float)}, index=idx)

    monkeypatch.setattr(te, "ensure_qlib", lambda cfg: None)
    monkeypatch.setattr(te, "load_applied_lgb_kwargs", lambda cfg: None)
    monkeypatch.setattr(
        te,
        "build_handler_dataset",
        lambda cfg, **kw: {
            "dataset": _FakeDataset(),
            "end": "2026-12-25",
            "extra_features": [],
            "instruments": "csi800",
            "segments": {"train": ["a", "b"], "valid": ["c", "d"], "test": ["e", None]},
        },
    )
    monkeypatch.setattr(te, "predict_to_frame", _pred)
    monkeypatch.setattr(te, "filter_pred_tradeable", lambda pred, cfg: pred)
    from app.services.production import universe

    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)
    monkeypatch.setattr(qlib.workflow, "R", _FakeR())

    signals, state = tmp_path / "signals", tmp_path / "state"
    (signals / "models").mkdir(parents=True)
    state.mkdir()
    for name in ("a", "b"):
        (signals / "models" / f"{name}.pkl").write_bytes(pickle.dumps({"old": name}))
    old_idx = pd.MultiIndex.from_product([pd.to_datetime(["2026-12-22", "2026-12-23"]), INSTS],
                                         names=["datetime", "instrument"])
    old = pd.DataFrame({"score": -np.arange(len(old_idx), dtype=float)}, index=old_idx)
    (signals / "pred_latest.pkl").write_bytes(pickle.dumps(old))
    (signals / "pred_tradeable.pkl").write_bytes(pickle.dumps(old))
    (signals / "pred_latest.meta.json").write_text(json.dumps({"asof": "old"}), encoding="utf-8")

    def make_cfg(*classes: str) -> dict:
        return {
            "paths": {"signal_dir": str(signals), "state_dir": str(state)},
            "label": {"expression": "x", "name": "RET5"},
            "capabilities": {"dataset": "Alpha158"},
            "ensemble": {
                "experiment_name": "t",
                "method": "average_zscore",
                "models": [
                    {"name": n, "class": c, "module_path": mod.__name__}
                    for n, c in zip(("a", "b"), classes)
                ],
            },
        }

    return signals, state, make_cfg


def _live(signals: Path) -> dict:
    return {
        "models": sorted(p.name for p in (signals / "models").glob("*.pkl")),
        "model_a": pickle.loads((signals / "models" / "a.pkl").read_bytes()),
        "pred": (signals / "pred_latest.pkl").read_bytes(),
        "meta": json.loads((signals / "pred_latest.meta.json").read_text()),
    }


def test_failed_member_does_not_touch_live_models_or_signal(env):
    signals, state, make_cfg = env
    before = _live(signals)
    with pytest.raises(RuntimeError, match="partial ensemble"):
        te.train_and_publish(make_cfg("Good", "Bad"))
    assert _live(signals) == before
    assert not any((signals / ".staging").iterdir())
    assert not (state / "last_train.json").exists()


def test_no_trained_model_raises_without_touching_live(env):
    signals, _, make_cfg = env
    before = _live(signals)
    with pytest.raises(RuntimeError, match="no model trained"):
        te.train_and_publish(make_cfg("Bad", "Bad"), publish=False)
    assert _live(signals) == before


def test_successful_publish_swaps_models_and_keeps_backup(env):
    signals, state, make_cfg = env
    meta = te.train_and_publish(make_cfg("Good", "Good"))
    live = _live(signals)
    assert live["models"] == ["a.pkl", "b.pkl"]
    assert isinstance(live["model_a"], _Good)
    official = pickle.loads(live["pred"])
    assert sorted({str(d.date()) for d in official.index.get_level_values("datetime")}) == [
        "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"]
    assert live["meta"]["run_id"] == "run-test"
    assert live["meta"]["producer"] == "train_publish" and live["meta"]["parent_release_id"]
    assert live["meta"]["official"]["new_dates"] == 2
    from app.services.production import publication as pub

    manifest = json.loads((signals / "models" / "manifest.json").read_text())
    ref = pub.open_current(make_cfg("Good", "Good")).manifest["models"]
    assert ref["members_digest"] == manifest["members_digest"]
    backup = Path(meta["model_backup_dir"])
    assert pickle.loads((backup / "a.pkl").read_bytes()) == {"old": "a"}
    assert json.loads((state / "last_train.json").read_text())["trained_models"] == ["a", "b"]
    assert not list(signals.glob(".*.tmp-*"))


def test_challenger_mode_never_touches_live(env):
    signals, state, make_cfg = env
    before = _live(signals)
    meta = te.train_and_publish(make_cfg("Good", "Bad"), publish=False)
    assert _live(signals) == before
    assert meta["skipped_models"][0].startswith("b:fit_error:")
    assert sorted(p.name for p in Path(meta["model_dir"]).glob("*.pkl")) == ["a.pkl"]
    assert Path(meta["signal_path"]).is_file() and not (signals / "pred_a158.pkl").exists()
    assert (state / "last_train_a158.json").exists()


def test_full_publish_writes_pinned_manifest(env):
    from app.services.production import fitted_state as fs

    signals, _, make_cfg = env
    meta = te.train_and_publish(make_cfg("Good", "Good"))
    manifest = fs.read_manifest(signals / "models")
    assert sorted(manifest["members"]) == ["a", "b"]
    assert manifest["feature_schema"]["names"] == ["f0"]
    assert manifest["label"]["expression"] == "x"
    assert (signals / "models" / fs.FITTED_DATASET).exists()
    assert meta["fitted_state"]["mode"] == "pinned"
    assert set(fs.load_members(signals / "models", manifest)) == {"a", "b"}


def test_subset_publish_is_refused_before_training(env):
    signals, _, make_cfg = env
    before = _live(signals)
    with pytest.raises(ValueError, match="refuse partial publish"):
        te.train_and_publish(make_cfg("Good", "Good"), model_names=["a"])
    assert _live(signals) == before
    assert not (signals / ".staging").exists() or not any((signals / ".staging").iterdir())


def test_subset_challenger_gets_its_own_consistent_candidate(env):
    from app.services.production import candidates
    from app.services.production import fitted_state as fs

    signals, _, make_cfg = env
    cfg = make_cfg("Good", "Good")
    full = te.train_and_publish(cfg, publish=False)
    part = te.train_and_publish(cfg, publish=False, model_names=["a"], label={"expression": "y"})
    assert candidates.open_candidate(cfg, full["candidate_id"], verify=True)["state"]["status"] == "staged"
    assert candidates.open_candidate(cfg, part["candidate_id"], verify=True)["state"]["status"] == "research_only"
    assert candidates.latest_pred_path(cfg, "a158") == Path(full["signal_path"])
    ch = Path(part["model_dir"])
    assert sorted(p.name for p in ch.glob("*.pkl")) == ["a.pkl"]
    manifest = fs.read_manifest(ch)
    assert sorted(manifest["members"]) == ["a"] and manifest["label"]["expression"] == "y"
    assert set(fs.load_members(ch, manifest)) == {"a"}


class _NoValid(_Good):
    pass


def test_missing_valid_prediction_refuses_publish_and_challenger_falls_back(env, monkeypatch):
    signals, state, make_cfg = env
    base_pred = te.predict_to_frame

    def _pred(model, dataset, segment="test"):
        if segment == "valid" and isinstance(model, _NoValid):
            raise RuntimeError("no valid")
        return base_pred(model, dataset, segment)

    monkeypatch.setattr(te, "predict_to_frame", _pred)
    sys.modules["fake_models_for_publish_test"].NoValid = _NoValid
    cfg = make_cfg("Good", "NoValid")
    cfg["ensemble"]["weight_mode"] = "valid_icir"
    before = _live(signals)
    with pytest.raises(RuntimeError, match="no valid predictions for \\['b'\\]"):
        te.train_and_publish(cfg)
    assert _live(signals) == before

    meta = te.train_and_publish(cfg, publish=False)
    assert meta["ensemble_weights"] is None
    assert meta["ensemble_weight_fallback"].startswith("equal_weights:no_valid_pred")


def test_untrustworthy_valid_weights_refuse_publish_and_challenger_records_reason(env, monkeypatch):
    from app.services.production.evaluation_contract import InsufficientSample

    signals, _, make_cfg = env

    def _thin(*a, **k):
        raise InsufficientSample("a: only 3 valid days with >=20 labeled names")

    monkeypatch.setattr(te, "compute_valid_icir_weights", _thin)
    cfg = make_cfg("Good", "Good")
    cfg["ensemble"]["weight_mode"] = "valid_icir"
    before = _live(signals)
    with pytest.raises(RuntimeError, match="refuse to publish without valid weights"):
        te.train_and_publish(cfg)
    assert _live(signals) == before

    meta = te.train_and_publish(cfg, publish=False)
    assert meta["ensemble_weights"] is None
    assert meta["ensemble_weight_fallback"] == "equal_weights:a: only 3 valid days with >=20 labeled names"


def test_manifest_rejects_weights_that_do_not_cover_members(tmp_path):
    from app.services.production import fitted_state as fs

    (tmp_path / "a.pkl").write_bytes(b"x")
    with pytest.raises(fs.FittedStateError, match="ensemble weights"):
        fs.write_manifest(tmp_path, dataset=_FakeDataset(), member_features={"a": None, "b": None}, kind="k",
                          built={}, label={}, ensemble={"weights": {"a": 1.0}}, run_id=None)


def test_stale_staging_from_dead_process_is_swept(env, monkeypatch):
    signals, _, make_cfg = env
    dead = signals / ".staging" / "models_alpha158_20261221_204100_999999999"
    dead.mkdir(parents=True)
    (dead / "x.pkl").write_bytes(b"x")
    te.train_and_publish(make_cfg("Good", "Good"), publish=False)
    assert not dead.exists()


def test_late_full_train_cannot_overwrite_a_newer_release(env, monkeypatch):
    from app.services.production import publication as pub

    signals, _, make_cfg = env
    cfg = make_cfg("Good", "Good")
    pub.ensure_bootstrapped(cfg)
    real_build = te.build_handler_dataset
    newer = {}

    def _build_while_someone_publishes(cfg, **kw):
        out = real_build(cfg, **kw)
        idx = pd.MultiIndex.from_product([pd.to_datetime(["2026-12-24"]), INSTS], names=["datetime", "instrument"])
        rel = pub.publish_release(cfg, pd.DataFrame({"score": [1.0, 2.0, 3.0]}, index=idx), {}, producer="online_update")
        newer["id"] = rel["release_id"]
        return out

    monkeypatch.setattr(te, "build_handler_dataset", _build_while_someone_publishes)
    with pytest.raises(pub.StaleBase):
        te.train_and_publish(cfg)
    assert pub.current_release_id(cfg) == newer["id"]
    assert pickle.loads((signals / "models" / "a.pkl").read_bytes()) == {"old": "a"}
    assert pub.publication_status(cfg)["ok"]
