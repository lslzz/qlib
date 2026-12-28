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
    monkeypatch.setattr(qlib.workflow, "R", _FakeR())

    signals, state = tmp_path / "signals", tmp_path / "state"
    (signals / "models").mkdir(parents=True)
    state.mkdir()
    for name in ("a", "b"):
        (signals / "models" / f"{name}.pkl").write_bytes(pickle.dumps({"old": name}))
    (signals / "pred_latest.pkl").write_bytes(pickle.dumps("old_pred"))
    (signals / "pred_tradeable.pkl").write_bytes(pickle.dumps("old_tradeable"))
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
        "pred": pickle.loads((signals / "pred_latest.pkl").read_bytes()),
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
    assert isinstance(live["pred"], pd.DataFrame)
    assert live["meta"]["run_id"] == "run-test"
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
    assert sorted(p.name for p in (signals / "models_challenger" / "alpha158").glob("*.pkl")) == ["a.pkl"]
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


def test_subset_publish_into_unpinned_live_dir_is_refused(env):
    signals, _, make_cfg = env
    before = _live(signals)
    with pytest.raises(RuntimeError, match="refuse partial publish"):
        te.train_and_publish(make_cfg("Good", "Good"), model_names=["a"])
    assert _live(signals) == before


def test_subset_retrain_merges_into_compatible_pinned_dir(env):
    from app.services.production import fitted_state as fs

    signals, _, make_cfg = env
    te.train_and_publish(make_cfg("Good", "Good"))
    first = fs.read_manifest(signals / "models")
    (signals / "models" / "b.pkl").write_bytes(pickle.dumps(_Good(tag="kept")))
    first["members"]["b"]["sha256"] = fs.sha256_file(signals / "models" / "b.pkl")
    (signals / "models" / fs.MANIFEST).write_text(json.dumps(first), encoding="utf-8")

    te.train_and_publish(make_cfg("Good", "Good"), model_names=["a"])
    manifest = fs.read_manifest(signals / "models")
    assert manifest["members"]["b"] == first["members"]["b"]
    assert manifest["ensemble"] == first["ensemble"]
    assert set(fs.load_members(signals / "models", manifest)) == {"a", "b"}


def test_subset_challenger_with_other_label_replaces_whole_dir(env):
    signals, _, make_cfg = env
    te.train_and_publish(make_cfg("Good", "Good"), publish=False)
    cfg = make_cfg("Good", "Good")
    te.train_and_publish(cfg, publish=False, model_names=["a"], label={"expression": "y"})
    ch = signals / "models_challenger" / "alpha158"
    assert sorted(p.name for p in ch.glob("*.pkl")) == ["a.pkl"]


def test_stale_staging_from_dead_process_is_swept(env, monkeypatch):
    signals, _, make_cfg = env
    dead = signals / ".staging" / "models_alpha158_20261221_204100_999999999"
    dead.mkdir(parents=True)
    (dead / "x.pkl").write_bytes(b"x")
    te.train_and_publish(make_cfg("Good", "Good"), publish=False)
    assert not dead.exists()
