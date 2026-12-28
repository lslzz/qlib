from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.services.production import online
from app.services.production import train_ensemble as te

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "production_pipeline.py"


@pytest.fixture()
def no_training(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("daily online step must not train")

    monkeypatch.setattr(te, "train_and_publish", _boom)


@pytest.mark.parametrize("reason", ["stale_or_unknown_age:5.0", "missing_models", "mode=retrain"])
def test_wanted_retrain_only_updates_prediction(monkeypatch, no_training, reason):
    monkeypatch.setattr(online, "need_retrain", lambda cfg: (True, reason))
    monkeypatch.setattr(online, "update_online_pred", lambda cfg: {"asof": "2026-12-25"})
    meta = online.run_online_step({"online": {}})
    assert meta["ok"] is True
    assert meta["online_decision"] == {
        "retrain": False,
        "retrain_wanted": True,
        "reason": reason,
        "rolling_error": None,
    }


def test_update_failure_reports_instead_of_retraining(monkeypatch, no_training):
    monkeypatch.setattr(online, "need_retrain", lambda cfg: (False, "incremental_ok"))
    monkeypatch.setattr(online, "_signal_age_days", lambda cfg: 3.0)

    def _fail(cfg):
        raise FileNotFoundError("no saved models for online update")

    monkeypatch.setattr(online, "update_online_pred", _fail)
    meta = online.run_online_step({"online": {}})
    assert meta["ok"] is False
    assert meta["error"].startswith("update_failed:")
    assert meta["signal_age_sessions"] == 3.0


def test_alpha360_defaults_to_candidate(monkeypatch):
    seen = {}
    monkeypatch.setattr(te, "train_and_publish", lambda cfg, **kw: seen.update(kw) or {})
    te.train_alpha360({"capabilities": {}})
    assert seen["publish"] is False


def _load_cli():
    spec = importlib.util.spec_from_file_location("production_pipeline_cli", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "argv,dataset,publish",
    [
        (["train"], None, False),
        (["train", "Alpha158"], "Alpha158", False),
        (["train", "Alpha158", "--publish"], "Alpha158", True),
        (["train", "--publish"], None, True),
    ],
)
def test_cli_train_publishes_only_on_explicit_flag(monkeypatch, argv, dataset, publish):
    cli = _load_cli()
    seen = {}
    monkeypatch.setattr(cli, "train_and_publish", lambda cfg, **kw: seen.update(kw) or {})
    monkeypatch.setattr(cli, "_print", lambda obj: None)
    assert cli.main(argv) == 0
    assert seen == {"dataset_kind": dataset, "publish": publish}


@pytest.mark.parametrize("argv,publish", [(["train-alpha360"], False), (["train-alpha360", "--no-publish"], False),
                                          (["train-alpha360", "--publish"], True)])
def test_cli_alpha360_publish_flag(monkeypatch, argv, publish):
    cli = _load_cli()
    seen = {}
    monkeypatch.setattr(cli, "train_alpha360", lambda cfg, **kw: seen.update(kw) or {})
    monkeypatch.setattr(cli, "_print", lambda obj: None)
    assert cli.main(argv) == 0
    assert seen == {"publish": publish}


@pytest.mark.parametrize("query,publish", [("", False), ("&publish=true", True)])
def test_api_train_defaults_to_candidate(monkeypatch, query, publish):
    from app.main import app

    seen = {}
    monkeypatch.setattr(te, "train_and_publish", lambda cfg, **kw: seen.update(kw) or {"ok": True})
    with TestClient(app) as client:
        r = client.post(f"/api/production/run/train?async_mode=false{query}")
    assert r.status_code == 200, r.text
    assert seen["publish"] is publish
