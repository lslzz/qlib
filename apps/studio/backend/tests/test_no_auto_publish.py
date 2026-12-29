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


@pytest.fixture()
def lane(monkeypatch):
    from app.services.production import research

    calls = []
    monkeypatch.setattr(research, "run", lambda cfg, stages, **kw: calls.append(stages) or {"ok": True})
    return calls


@pytest.mark.parametrize("argv,stage", [(["train"], "train"), (["train", "Alpha158"], "train"),
                                        (["train", "alpha360"], "alpha360"), (["train-alpha360"], "alpha360"),
                                        (["train-alpha360", "--no-publish"], "alpha360")])
def test_cli_train_runs_on_the_research_lane(monkeypatch, lane, argv, stage):
    cli = _load_cli()
    monkeypatch.setattr(cli, "_print", lambda obj: None)
    monkeypatch.setattr(cli, "train_and_publish", lambda *a, **k: pytest.fail("trained outside the lane"))
    assert cli.main(argv) == 0 and lane == [[stage]]


@pytest.mark.parametrize("argv", [["train", "--publish"], ["train-alpha360", "--publish"], ["train", "Alpha999"]])
def test_cli_refuses_direct_publish(lane, argv, capsys):
    assert _load_cli().main(argv) == 2 and lane == []
    assert capsys.readouterr().err


def test_research_workspace_trains_a_candidate(monkeypatch):
    cli = _load_cli()
    seen = []
    monkeypatch.setattr(cli, "load_pipeline_config", lambda: {"research_run": {"run_id": "r"}})
    monkeypatch.setattr(cli, "_print", lambda obj: None)
    monkeypatch.setattr(cli, "train_and_publish", lambda cfg, **kw: seen.append(kw) or {})
    monkeypatch.setattr(cli, "train_alpha360", lambda cfg, **kw: seen.append(kw) or {})
    assert cli.main(["train", "Alpha158"]) == 0 and cli.main(["train-alpha360", "--no-publish"]) == 0
    assert seen == [{"dataset_kind": "Alpha158", "publish": False}, {"publish": False}]


def test_api_train_only_launches_candidates_on_the_lane(monkeypatch):
    from app.main import app
    from app.services.production import research

    launched = []
    monkeypatch.setattr(research, "launch_detached", lambda c, argv: launched.append(argv) or {"ok": True})
    monkeypatch.setattr(te, "train_and_publish", lambda *a, **k: pytest.fail("trained inside the API"))
    with TestClient(app) as client:
        assert client.post("/api/production/run/train?async_mode=false").status_code == 200
        assert client.post("/api/production/run/train?dataset=Alpha360").status_code == 200
        assert client.post("/api/production/run/train?publish=true").status_code == 400
        assert client.post("/api/production/run/train?dataset=x").status_code == 400
    assert launched == [("research", "train"), ("research", "alpha360")]
