import hashlib
import json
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
TERMS = {"min_forward_days": 15, "min_label_coverage": 0.9, "min_weeks": 2, "min_net_gain": 0.0,
         "max_drawdown_worsening": 0.02}


def _pred(dates, seed=0):
    idx = pd.MultiIndex.from_product([pd.to_datetime(list(dates)), INSTS], names=["datetime", "instrument"])
    return pd.DataFrame({"score": np.random.default_rng(seed).normal(size=len(idx))}, index=idx)


class World:
    def __init__(self, tmp, monkeypatch):
        root = tmp / "cn"
        (root / "calendars").mkdir(parents=True)
        (root / "calendars" / "day_future.txt").write_text("\n".join(ALL))
        (root / "instruments").mkdir()
        (root / "instruments" / "csi800.txt").write_text("".join(f"{i}\t{ALL[0]}\t{ALL[-1]}\n" for i in INSTS))
        prod = tmp / "prod"
        self.cfg = {"paths": {"provider_uri": str(root), "signal_dir": str(prod / "signals"),
                              "state_dir": str(prod / "state"), "report_dir": str(prod / "reports")},
                    "label": LABEL, "market": {"instruments": "csi300", "train_instruments": "csi800"},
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
        self.clock = "21:00:00"
        monkeypatch.setattr(cand, "_now", lambda: f"{ALL[self.n - 1]} {self.clock}")
        monkeypatch.setattr(pub, "clock", lambda: f"{ALL[self.n - 1]} {self.clock}")
        self.day(0)

    def _eval(self, cfg, pred, start=None, end=None, **k):
        mine = pred["score"].iloc[0] == _pred(ALL, 1)["score"].loc[pred.index[0]]
        ic = self.cand_ic if mine else 0.02
        return {"ic_main_board": {"ic_mean": ic, "icir": 0.5 * ic * 10},
                "sample": {"labeled_rows": len(pred), "label_coverage": 1.0}}

    def _weekly(self, cfg, base, other, start, end, **kw):
        self.compared = (base, other, kw)
        row = {"n_weeks": 3, "net_gain": self.weekly_gain, "drawdown_worsening": 0.0}
        out = {"frozen_exposure": row, "dynamic_exposure": row, "evidence_mode": "strict"}
        if kw.get("detail_dir") is not None:
            side = {"ledger": [], "closing_corporate_actions": [],
                    "nav": pd.Series([1.0], index=pd.to_datetime([start]))}
            out["details"] = cand.save_weekly_details(kw["detail_dir"], {
                m: {"base": side, "other": side} for m in ("frozen_exposure", "dynamic_exposure")})
        return out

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
    mid = w.run(15)
    assert mid["forward_days"] == 15 and mid["mature_forward_days"] == 10 and mid["status"] == "shadow"
    done = w.run(5)
    assert done["status"] == "awaiting_approval"
    assert (w.signals / "models" / "m.pkl").read_bytes() == b"live"
    c = cand.open_candidate(w.cfg, cid)
    rep = json.loads((c["path"] / "acceptance.json").read_text())
    assert rep["forward"]["range"]["start"] == ALL[60] and rep["forward"]["range"]["n_days"] == 15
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
    assert w.run(20)["status"] == "awaiting_approval"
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


def test_missing_terms_do_not_hold_the_shadow_slot(w):
    w.cfg["evolution"]["promotion"].pop("max_drawdown_worsening")
    cid = w.stage()
    out = cand.submit(w.cfg, cid)
    assert out["status"] == "research_only" and out["reason"] == "terms_missing:max_drawdown_worsening"
    assert cand.active(w.cfg) is None
    w.cfg["evolution"]["promotion"]["max_drawdown_worsening"] = 1.0
    assert cand.advance(w.cfg)["reason"] == "no_active_candidate"
    with pytest.raises(pub.PublishError):
        cand.approve(w.cfg, cid, approver="owner")
    fresh = cand.submit(w.cfg, w.stage())
    assert fresh["status"] == "shadow" and fresh["candidate_id"] != cid


def test_legacy_research_comparison_waits_for_an_audited_dismiss(w):
    cid = w.stage()
    c = cand.open_candidate(w.cfg, cid)
    cand._set_state(c, "research_comparison", terms={"missing": ["min_weeks"]})
    cand._json(cand.root(w.cfg) / cand.ACTIVE, {"candidate_id": cid})
    assert cand.advance(w.cfg)["held_by_legacy"]
    assert cand.list_candidates(w.cfg)["active"]["legacy_hold"]["terms"] == ["min_weeks"]
    cand.dismiss(w.cfg, cid, by="owner")
    assert cand.open_candidate(w.cfg, cid)["state"]["reason"] == "dismissed_by:owner"


@pytest.mark.parametrize("field,value,why", [("weekly_gain", -0.01, "net_gain"), ("cand_ic", 0.0, "ic_lift")])
def test_any_failed_criterion_rejects(w, field, value, why):
    cand.submit(w.cfg, w.stage())
    setattr(w, field, value)
    out = w.run(20)
    assert out["status"] == "rejected" and why in out["reason"]


def test_narrower_scope_cannot_take_over(w):
    cand.submit(w.cfg, w.stage(instruments="csi300"))
    assert "same_execution_scope" in w.run(20)["reason"]


def test_changed_live_bundle_and_tampering_are_refused(w):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    assert w.run(20)["status"] == "awaiting_approval"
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
    c = cand.open_candidate(w.cfg, cid)
    first, ledger = cand._forward(c)
    cand.advance(w.cfg)
    w.day(2)
    out = cand.advance(w.cfg)
    now, after = cand._forward(c)
    assert all(after[d] == ledger[d] for d in ledger) and out["missing_dates"] == [ALL[62]]
    pd.testing.assert_frame_equal(now.loc[first.index], first)
    assert list(now.index.get_level_values(0).unique().strftime("%Y-%m-%d")) == [ALL[60], ALL[61], ALL[63]]


def test_release_contract_and_history(w):
    a = pub.open_current(w.cfg)
    b_meta = w.day()
    b = pub.open_current(w.cfg)
    assert a.meta["model_version"] == b.meta["model_version"] and a.release_id != b.release_id
    assert b.manifest["label_id"] == pub.label_id(LABEL) and b.meta["data_label"].endswith(ALL[60])
    assert b.meta["data_version"] == pub.data_version(w.cfg) != a.meta["data_version"]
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


def _terms(**kw):
    return cand.acceptance_terms(evolve._evo_cfg({"evolution": {"promotion": {**TERMS, **kw}}}))


def test_promotion_terms_are_validated_before_freezing():
    full = _terms()
    assert full["ready"] and full["promotion"]["min_net_gain"] == 0.0
    assert full["spec"]["max_drawdown_worsening"]["unit"] == "MDD_base-MDD_candidate"
    empty = cand.acceptance_terms(evolve._evo_cfg({}))
    assert empty["missing"] == list(cand.REQUIRED_TERMS) and not empty["ready"]
    for bad in (0, -1, True, float("nan"), float("inf"), 2.5):
        assert _terms(min_weeks=bad)["errors"]
    assert _terms(min_label_coverage=1.2)["errors"] and _terms(max_drawdown_worsening=-0.01)["errors"]
    assert _terms(min_weeks=3)["errors"] == ["unreachable:min_weeks=3_needs_20_sessions"]
    assert _terms(unknown=1)["errors"] == ["unknown:unknown_term"]
    vague = cand.acceptance_terms(evolve._evo_cfg({"evolution": {"promotion": TERMS, "promote_long_icir_lift": 0.02}}))
    assert not vague["ready"] and vague["errors"][0].startswith("ambiguous:long_icir")


def test_cli_terms_lists_missing_keys(w, monkeypatch):
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "production_pipeline.py"
    spec = importlib.util.spec_from_file_location("pipeline_cli_terms", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    shown = []
    monkeypatch.setattr(cli, "load_pipeline_config", lambda: w.cfg)
    monkeypatch.setattr(cli, "_print", shown.append)
    assert cli.main(["candidates", "terms"]) == 0
    w.cfg["evolution"]["promotion"] = {}
    assert cli.main(["candidates", "terms"]) == 1 and shown[-1]["missing"] == list(cand.REQUIRED_TERMS)


def test_ae13_official_scores_and_late_shadows(w, monkeypatch):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.run(3)
    a = ALL[62]
    first = pub.open_current(w.cfg).load().loc[pd.Timestamp(a)].copy()
    # The same day is recomputed and republished; the official section keeps its first owner.
    meta = {"label": LABEL, "instruments": "csi800", "ensemble_weights": {"m": 1.0}}
    pub.publish_release(w.cfg, _pred(ALL[:w.n]) * -1, meta, producer="online_update")
    w.day()
    late = ALL[63]
    monkeypatch.setattr(cand, "_now", lambda: f"{ALL[64]} 14:46:00")
    cand.advance(w.cfg)
    monkeypatch.setattr(cand, "_now", lambda: f"{ALL[w.n - 1]} 21:00:00")
    out = w.run(16)
    assert out["status"] == "insufficient" and "unpaired_days" in out["reason"]
    rep = json.loads((cand.candidate_dir(w.cfg, cid) / "acceptance.json").read_text())
    assert rep["unpaired"] == {late: ["shadow:late"]}
    base, other, kw = w.compared
    pd.testing.assert_frame_equal(base.loc[pd.Timestamp(a)], first)
    assert pd.Timestamp(late) not in other.index.get_level_values("datetime")
    assert len(kw["pairs"]) == 15


@pytest.mark.parametrize("case,why", [("missing", "official:owner_missing"), ("unknown", "official:owner_unknown"),
                                      ("effective", "official:not_effective_by_cutoff"),
                                      ("frozen", "before_freeze")])
def test_unprovable_official_days_are_not_paired(w, monkeypatch, case, why):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.run(2)
    c = cand.open_candidate(w.cfg, cid)
    rel = pub.open_current(w.cfg)
    d = ALL[60]
    ledger = rel.ledger()
    if case == "missing":
        ledger.pop(d)
    elif case == "unknown":
        ledger[d] = "ghost"
    elif case == "effective":
        owner = pub.releases_root(w.cfg) / ledger[d] / pub.META
        m = json.loads(owner.read_text())
        owner.write_text(json.dumps({**m, "effective_from": f"{ALL[62]} 09:30:00"}))
    else:
        c["state"]["forward_after"] = d
    (rel.path / pub.LEDGER).write_text(json.dumps(ledger))
    rows = {r["session"]: r for r in cand.pair_days(w.cfg, c, rel, rel.load())}
    assert why in rows[d]["reasons"] and not rows[d]["paired"]


def test_shadow_commits_are_idempotent_and_crash_safe(w, monkeypatch):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.run(1)
    c = cand.open_candidate(w.cfg, cid)
    rows, ledger = cand._forward(c)
    e = ledger[ALL[60]]
    assert e["available_at"] == f"{ALL[61]} 09:30:00"
    assert cand.commit_shadow(w.cfg, c, ALL[60], rows, generated_at="x", used_data=None) == e
    with pytest.raises(pub.PublishError, match="already frozen"):
        cand.commit_shadow(w.cfg, c, ALL[60], rows * 2, generated_at="x", used_data=None)
    assert (c["path"] / "shadow" / "conflicts.jsonl").is_file()
    w.day()
    real = cand._json

    def crash(path, obj):
        if path.name == "manifest.json":
            raise OSError("power cut")
        real(path, obj)

    with monkeypatch.context() as m:
        m.setattr(cand, "_json", crash)
        with pytest.raises(OSError):
            cand.advance(w.cfg)
    assert list(cand.shadow_manifest(c)["days"]) == [ALL[60]]
    assert cand.advance(w.cfg)["forward_days"] == 2


def test_approval_rechecks_trading_rules_expiry_and_concurrent_updates(w, monkeypatch):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.run(20)
    w.day()  # a plain daily refresh keeps the evidence valid
    c = cand.open_candidate(w.cfg, cid)
    assert cand._invalidate_reason(w.cfg, c["state"]) is None
    real = cand._predict

    def racing(cfg, cc, end):
        w.day()
        return real(cfg, cc, end)

    with monkeypatch.context() as m:
        m.setattr(cand, "_predict", racing)
        with pytest.raises(pub.PublishError, match="changed during approval"):
            cand.approve(w.cfg, cid, approver="owner")
    w.cfg["capabilities"] = {"portfolio": {"weekly_replay": {"preset": "top5"}}}
    with pytest.raises(pub.PublishError, match="trading_rules_changed"):
        cand.approve(w.cfg, cid, approver="owner")
    assert cand.open_candidate(w.cfg, cid)["state"]["status"] == "invalidated"


def test_expired_evidence_cannot_be_approved(w):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.run(20)
    w.day(11)
    with pytest.raises(pub.PublishError, match="evidence_expired"):
        cand.approve(w.cfg, cid, approver="owner")


def test_interrupted_approval_and_rollback_recover_once(w, monkeypatch):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.run(20)
    with monkeypatch.context() as m:
        m.setattr(cand, "_finish_approval", lambda *a: (_ for _ in ()).throw(OSError("crash")))
        with pytest.raises(OSError):
            cand.approve(w.cfg, cid, approver="owner")
    rid = pub.current_release_id(w.cfg)
    assert cand.advance(w.cfg)["reason"] == "no_active_candidate"
    assert cand.open_candidate(w.cfg, cid)["state"]["release_id"] == rid
    with pytest.raises(pub.PublishError):
        cand.approve(w.cfg, cid, approver="owner")
    assert pub.current_release_id(w.cfg) == rid

    real = cand._json

    def crash(path, obj):
        if path.name == "last_promotion.json" and "rollback" in obj:
            raise OSError("crash")
        real(path, obj)

    with monkeypatch.context() as m:
        m.setattr(cand, "_json", crash)
        with pytest.raises(OSError):
            cand.rollback(w.cfg, cid, by="owner")
    back = pub.current_release_id(w.cfg)
    cand.advance(w.cfg)
    assert cand.open_candidate(w.cfg, cid)["state"]["rollback_release_id"] == back
    with pytest.raises(pub.PublishError, match="already rolled back"):
        cand.rollback(w.cfg, cid, by="owner")


def test_retryable_failures_reuse_the_frozen_window(w, monkeypatch):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    seen = []

    def down(cfg, base, other, start, end, **kw):
        seen.append((start, end))
        raise OSError("quotes down")

    monkeypatch.setattr(cand, "weekly_comparison", down)
    out = w.run(22)
    assert out["status"] == "insufficient" and out["retries"] == 3 and len(set(seen)) == 1
    assert cand.open_candidate(w.cfg, cid)["state"]["next_step"] == "inspect_and_restage"


def test_undeclared_scope_and_proxy_evidence_cannot_pass(w, monkeypatch):
    assert cand._same_scope(w.cfg, {"instruments": "csi800"}, {})["result"] == "missing"
    cand.submit(w.cfg, w.stage())
    monkeypatch.setattr(cand, "weekly_comparison", lambda *a, **k: {**w._weekly(*a, **k), "evidence_mode": "proxy"})
    out = w.run(20)
    assert out["status"] == "insufficient" and "weekly_evidence" in out["reason"]


def test_ae15_snapshot_names_container_owner_and_report(w, monkeypatch):
    monkeypatch.setattr(evaluate, "evaluate_pred_frame", _REAL_EVAL)
    monkeypatch.setattr(evaluate, "_label_frame", lambda cfg, s, e: _pred(ALL[:w.n], 3)["score"])
    owner = w.day()["release_id"]
    second = pub.publish_release(w.cfg, _pred(ALL[:w.n], 7), {"label": LABEL}, producer="online_update")
    (Path(w.cfg["paths"]["report_dir"]) / "weekly_report.json").write_text(json.dumps(
        {"artifact": "weekly_summary", "release_id": owner, "data_version": pub.data_version(w.cfg)}))
    evaluate.evaluate_production_signal(w.cfg)
    snap = export_snapshot(w.cfg)
    d = Path(snap["path"])
    man = json.loads((d / "manifest.json").read_text())
    prov = man["provenance"]
    assert prov["container"] == second["release_id"] and prov["scores_owner"] == owner
    assert prov["report"]["release_id"] == second["release_id"] and prov["report"]["score_kind"] == pub.OFFICIAL
    assert man["omitted_optional"] == {"weekly_report.json": "other_release"}
    assert not (d / "weekly_report.json").exists()
    ev_path = Path(w.cfg["paths"]["report_dir"]) / "latest_eval.json"
    ev = json.loads(ev_path.read_text())
    ev["identity"]["score_kind"] = pub.PRED
    ev_path.write_text(json.dumps(ev))
    with pytest.raises(pub.PublishError, match="score_kind"):
        export_snapshot(w.cfg)


def test_pruning_keeps_frozen_candidate_evidence(w):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.run(1)
    c = cand.open_candidate(w.cfg, cid)
    base = c["state"]["base_release"]
    assert f"candidate:{cid}" in pub.release_references(w.cfg)[base]
    cand._set_state(c, "rejected", reason="test")
    plain = w.stage()
    w.stage()
    w.cfg["evolution"]["keep_candidates"] = 1
    assert cand.prune(w.cfg) == [plain]
    assert (c["path"] / cand.PRED).is_file() and (c["path"] / "base_replay.pkl").is_file()


def test_approval_needs_the_recorded_weekly_fills(w):
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.run(20)
    c = cand.open_candidate(w.cfg, cid)
    det = json.loads((c["path"] / "acceptance.json").read_text())["weekly"]["details"]
    (c["path"] / "weekly_details" / det["dir"] / "dynamic_exposure_base.json").unlink()
    with pytest.raises(pub.PublishError, match="weekly_details_altered"):
        cand.approve(w.cfg, cid, approver="owner")
