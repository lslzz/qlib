import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.services.production import candidates as cand
from app.services.production import evaluate, evolve, universe
from app.services.production import publication as pub
from app.services.production.snapshot_export import export_snapshot

_REAL_EVAL = evaluate.evaluate_pred_frame
LABEL = {"expression": "Ref($close, -5) / Ref($close, -1) - 1", "name": "RET5"}
ALL = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-06", periods=120)]
INSTS = [f"SH60{i:04d}" for i in range(12)]
TERMS = {"min_forward_days": 10, "min_label_coverage": 0.9, "min_weeks": 2, "min_net_gain": 0.0,
         "max_drawdown_worsening": 0.02}


def _pred(dates, seed=0):
    idx = pd.MultiIndex.from_product([pd.to_datetime(list(dates)), INSTS], names=["datetime", "instrument"])
    return pd.DataFrame({"score": np.random.default_rng(seed).normal(size=len(idx))}, index=idx)


class World:
    def __init__(self, tmp, monkeypatch):
        root = tmp / "cn"
        (root / "calendars").mkdir(parents=True)
        prod = tmp / "prod"
        self.cfg = {"paths": {"provider_uri": str(root), "signal_dir": str(prod / "signals"),
                              "state_dir": str(prod / "state"), "report_dir": str(prod / "reports")},
                    "label": LABEL, "market": {"instruments": "csi300"},
                    "evolution": {"lookback_days": 10, "long_lookback_days": 30, "promotion": dict(TERMS)}}
        for k in ("signal_dir", "state_dir", "report_dir"):
            Path(self.cfg["paths"][k]).mkdir(parents=True)
        self.signals = Path(self.cfg["paths"]["signal_dir"])
        (self.signals / "models").mkdir()
        (self.signals / "models" / "m.pkl").write_bytes(b"live")
        self.n = 60
        self.tmp = tmp
        self.cand_ic, self.weekly_gain = 0.05, 0.01
        monkeypatch.setattr(universe, "filter_pred_tradeable", lambda p, c: p)
        monkeypatch.setattr(evaluate, "evaluate_pred_frame", self._eval)
        monkeypatch.setattr(cand, "_predict", lambda cfg, c, end: _pred([d for d in ALL if d <= end], 1))
        monkeypatch.setattr(cand, "weekly_comparison", self._weekly)
        monkeypatch.setattr(cand, "_now", lambda: f"{ALL[self.n - 1]} 21:00:00")
        self.day(0)

    def _eval(self, cfg, pred, start=None, end=None, **k):
        mine = pred["score"].iloc[0] == _pred(ALL, 1)["score"].loc[pred.index[0]]
        ic = self.cand_ic if mine else 0.02
        return {"ic_main_board": {"ic_mean": ic, "icir": 0.5 * ic * 10},
                "sample": {"labeled_rows": len(pred), "label_coverage": 1.0}}

    def _weekly(self, cfg, base, other, start, end):
        row = {"n_weeks": 3, "net_gain": self.weekly_gain, "drawdown_worsening": 0.0}
        return {"frozen_exposure": row, "dynamic_exposure": row}

    def day(self, step=1):
        self.n += step
        cal = ALL[:self.n]
        (Path(self.cfg["paths"]["provider_uri"]) / "calendars" / "day.txt").write_text("\n".join(cal))
        meta = {"label": LABEL, "instruments": "csi800", "ensemble_weights": {"m": 1.0}}
        return pub.publish_release(self.cfg, _pred(cal), meta, producer="online_update")

    def stage(self, **extra):
        d = self.tmp / f"m{cand._sha256(self.signals / 'CURRENT.json')[:4]}{len(list(self.tmp.iterdir()))}"
        d.mkdir()
        (d / "m.pkl").write_bytes(str(d).encode())
        meta = {"label": LABEL, "instruments": "csi800", "ensemble_weights": {"m": 1.0}, **extra}
        return cand.stage(self.cfg, _pred(ALL[:self.n], 1), meta, source="retrain", models=d)["candidate_id"]

    def run(self, days):
        out = None
        for _ in range(days):
            self.day()
            out = cand.advance(self.cfg)
        return out


@pytest.fixture()
def w(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def test_candidate_needs_forward_validation_and_named_approval(w):
    cid = w.stage()
    out = cand.submit(w.cfg, cid)
    assert out["status"] == "shadow" and out["forward_after"] == ALL[59]
    with pytest.raises(pub.PublishError, match="candidate is shadow"):
        cand.approve(w.cfg, cid, approver="me")
    assert (w.signals / "models" / "m.pkl").read_bytes() == b"live"
    mid = w.run(10)
    assert mid["forward_days"] == 10 and mid["mature_forward_days"] == 5 and mid["status"] == "shadow"
    done = w.run(5)
    assert done["status"] == "awaiting_approval"
    assert (w.signals / "models" / "m.pkl").read_bytes() == b"live"
    c = cand.open_candidate(w.cfg, cid)
    rep = json.loads((c["path"] / "acceptance.json").read_text())
    assert rep["forward"]["range"]["start"] == ALL[60] and rep["forward"]["range"]["n_days"] == 10
    assert {x["result"] for x in rep["criteria"]} == {"pass"}

    before = w.signals / "CURRENT.json"
    prev = pub.current_release_id(w.cfg)
    with pytest.raises(pub.PublishError, match="named approver"):
        cand.approve(w.cfg, cid, approver=" ")
    res = cand.approve(w.cfg, cid, approver="owner", note="ok")
    live = pub.open_current(w.cfg)
    assert live.release_id == res["release_id"] and live.meta["parent_release_id"] == prev and before.exists()
    assert live.meta["approved_by"] == "owner" and live.meta["gate_report"]["candidate_id"] == cid
    assert live.meta["model_version"] == c["manifest"]["model_version"]
    assert (w.signals / "models" / "m.pkl").read_bytes() != b"live"
    assert cand.active(w.cfg) is None
    with pytest.raises(pub.PublishError):
        cand.approve(w.cfg, cid, approver="owner")


def _promote(w):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    assert w.run(15)["status"] == "awaiting_approval"
    return cid, cand.approve(w.cfg, cid, approver="owner")


def test_rollback_restores_previous_champion_without_rewriting_history(w, monkeypatch):
    cid, res = _promote(w)
    w.day()
    official = pub.open_current(w.cfg).load()
    with pytest.raises(pub.PublishError, match="named operator"):
        cand.rollback(w.cfg, cid, by=" ")
    with pytest.raises(pub.PublishError, match="latest promotion"):
        cand.rollback(w.cfg, "other", by="owner")

    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "production_pipeline.py"
    spec = importlib.util.spec_from_file_location("pipeline_cli_rollback", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    shown = []
    monkeypatch.setattr(cli, "load_pipeline_config", lambda: w.cfg)
    monkeypatch.setattr(cli, "_print", shown.append)
    assert cli.main(["candidates", "rollback", cid]) == 2
    assert cli.main(["candidates", "rollback", cid, "owner", "drift"]) == 0

    live = pub.open_current(w.cfg)
    assert live.release_id == shown[0]["release_id"] and live.meta["republished_from"] == res["previous_release"]
    assert live.meta["rollback"]["by"] == "owner" and live.meta["rollback"]["note"] == "drift"
    assert (w.signals / "models" / "m.pkl").read_bytes() == b"live"
    pd.testing.assert_frame_equal(live.load(), official)
    assert cand.open_candidate(w.cfg, cid)["state"]["status"] == "rolled_back"
    with pytest.raises(pub.PublishError, match="already rolled back"):
        cand.rollback(w.cfg, cid, by="owner")


def test_rollback_refuses_unrelated_live_signal_or_snapshot(w):
    cid, _ = _promote(w)
    model = evolve._champion_dir(w.cfg) / "models" / "m.pkl"
    model.write_bytes(b"swapped")
    current = pub.current_release_id(w.cfg)
    with pytest.raises(pub.PublishError, match="models do not match"):
        cand.rollback(w.cfg, cid, by="owner")
    assert pub.current_release_id(w.cfg) == current
    model.write_bytes(b"live")
    pub.publish_release(w.cfg, _pred(ALL[:w.n]), {"label": LABEL}, producer="train_publish")
    current = pub.current_release_id(w.cfg)
    with pytest.raises(pub.PublishError, match="no longer this promotion"):
        cand.rollback(w.cfg, cid, by="owner")
    assert pub.current_release_id(w.cfg) == current


def test_only_one_candidate_is_in_flight(w):
    first = w.stage()
    cand.submit(w.cfg, first)
    second = cand.submit(w.cfg, w.stage())
    assert second["status"] == "research_only"
    assert evolve.run_challenger_retrain(w.cfg, force=True)["reason"] == f"candidate_in_flight:{first}"
    assert evolve.adapt_ensemble_weights(w.cfg)["reason"] == f"candidate_in_flight:{first}"
    cand.dismiss(w.cfg, first, by="owner")
    assert cand.active(w.cfg) is None


def test_missing_terms_stay_a_research_comparison(w):
    w.cfg["evolution"]["promotion"].pop("max_drawdown_worsening")
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.cfg["evolution"]["promotion"]["max_drawdown_worsening"] = 1.0  # cannot be loosened after the freeze
    assert w.run(15)["status"] == "research_comparison"
    with pytest.raises(pub.PublishError):
        cand.approve(w.cfg, cid, approver="owner")


@pytest.mark.parametrize("field,value,why", [("weekly_gain", -0.01, "net_gain"), ("cand_ic", 0.0, "ic_lift")])
def test_any_failed_criterion_rejects(w, field, value, why):
    cand.submit(w.cfg, w.stage())
    setattr(w, field, value)
    out = w.run(15)
    assert out["status"] == "rejected" and why in out["reason"]


def test_narrower_scope_cannot_take_over(w):
    cand.submit(w.cfg, w.stage(instruments="csi300"))
    assert "same_execution_scope" in w.run(15)["reason"]


def test_changed_live_bundle_and_tampering_are_refused(w):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    assert w.run(15)["status"] == "awaiting_approval"
    d = cand.candidate_dir(w.cfg, cid)
    report = (d / "acceptance.json").read_bytes()
    (d / "acceptance.json").write_bytes(report + b" ")
    with pytest.raises(pub.PublishError, match="altered"):
        cand.approve(w.cfg, cid, approver="owner")
    (d / "acceptance.json").write_bytes(report)
    (w.signals / "models" / "m.pkl").write_bytes(b"other")
    with pytest.raises(pub.PublishError, match="changed since"):
        cand.approve(w.cfg, cid, approver="owner")
    assert cand.active(w.cfg) is None


def test_shadow_history_is_append_only(w):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.run(2)
    p = cand.candidate_dir(w.cfg, cid) / "shadow.pkl"
    first = pickle.loads(p.read_bytes())
    cand.advance(w.cfg)
    w.day(2)
    cand.advance(w.cfg)
    now = pickle.loads(p.read_bytes())
    pd.testing.assert_frame_equal(now.loc[first.index], first)
    assert list(now.index.get_level_values(0).unique().strftime("%Y-%m-%d")) == [ALL[60], ALL[61], ALL[63]]


def test_release_contract_and_history(w):
    a = pub.open_current(w.cfg)
    b_meta = w.day()
    b = pub.open_current(w.cfg)
    assert a.meta["model_version"] == b.meta["model_version"] and a.release_id != b.release_id
    assert b.manifest["label_id"] == pub.label_id(LABEL) and b.meta["data_version"].endswith(ALL[60])
    assert b.meta["signal_data_cutoff"] == ALL[60]
    assert b.meta["generated_at"] <= b.meta["published_at"] < b.meta["effective_from"]
    assert b_meta["effective_from"].endswith("09:30:00")
    h = pub.history_classes(w.cfg, b)
    assert h["legacy_unverified"] == 60 and sum(h.values()) == 61
    assert pub.effective_from(w.cfg, f"{ALL[10]} 08:00:00", ALL[9]) == f"{ALL[10]} 09:30:00"
    assert pub.effective_from(w.cfg, f"{ALL[10]} 10:00:00", ALL[9]) == f"{ALL[11]} 09:30:00"


def test_snapshot_export_is_bound_to_one_release(w, monkeypatch):
    monkeypatch.setattr(evaluate, "evaluate_pred_frame", _REAL_EVAL)
    with pytest.raises(pub.PublishError, match="latest_eval"):
        export_snapshot(w.cfg)
    monkeypatch.setattr(evaluate, "filter_pred_tradeable", lambda p, c: p)
    monkeypatch.setattr(evaluate, "_label_frame", lambda cfg, s, e: _pred(ALL[:w.n], 3)["score"])
    ev = evaluate.evaluate_production_signal(w.cfg)
    assert ev["range"]["end"] == ALL[w.n - 6]
    snap = export_snapshot(w.cfg)
    d = Path(snap["path"])
    man = json.loads((d / "manifest.json").read_text())
    assert man["release_id"] == pub.current_release_id(w.cfg) and man["status"] == "complete"
    for f in man["files"]:
        raw = (d / f["name"]).read_bytes()
        assert len(raw) == f["size"] and hashlib.sha256(raw).hexdigest() == f["sha256"]
    assert export_snapshot(w.cfg)["snapshot_id"] == snap["snapshot_id"]
    assert "accepted_factors.json" in man["missing_optional"]
    evolve.append_ic_history(w.cfg, ev)
    evolve.append_ic_history(w.cfg, ev)
    assert len(evolve._read_ic_history(w.cfg)) == 1
    w.day()
    with pytest.raises(pub.PublishError, match="not bound"):
        export_snapshot(w.cfg)
