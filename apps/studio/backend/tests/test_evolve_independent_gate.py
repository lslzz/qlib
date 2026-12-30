from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.services.production import challengers as ch
from app.services.production import evolve
from app.services.production import label_ab

RET5 = "Ref($close, -5) / Ref($close, -1) - 1"
CAL = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=60)]
INSTS = [f"SH60{i:04d}" for i in range(10)]


def _pred(seed: int = 0, dates=CAL) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product([pd.to_datetime(list(dates)), INSTS], names=["datetime", "instrument"])
    return pd.DataFrame({"score": np.random.default_rng(seed).normal(size=len(idx))}, index=idx)


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(obj))


@pytest.fixture()
def cfg(tmp_path):
    root = tmp_path / "cn_data"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("\n".join(CAL) + "\n", encoding="utf-8")
    signals, state = tmp_path / "signals", tmp_path / "state"
    signals.mkdir()
    state.mkdir()
    _dump(signals / "pred_latest.pkl", _pred(0))
    return {
        "paths": {"provider_uri": str(root), "signal_dir": str(signals), "state_dir": str(state),
                  "report_dir": str(tmp_path / "reports")},
        "label": {"expression": RET5, "name": "RET5"},
        "evolve": {"enabled": True},
    }


def _ev(ic, ir=0.5):
    return {"ic_main_board": {"ic_mean": ic, "icir": ir}}


def test_gate_pair_scores_both_sides_on_the_same_mature_sample(cfg, monkeypatch):
    from app.services.production import evaluate as evaluate_mod

    seen = []

    def _eval(cfg, pred, start=None, end=None):
        seen.append((len(pred), start, end))
        return _ev(0.02 + 0.01 * (len(seen) % 2 == 0))

    monkeypatch.setattr(evaluate_mod, "evaluate_pred_frame", _eval)
    g = evolve.gate_pair(cfg, _pred(0), _pred(1), {"lookback_days": 20, "long_lookback_days": 40})
    assert g["promote"] is True
    assert g["short"]["range"] == {"start": CAL[-25], "end": CAL[-6], "n_days": 20}
    assert g["long"]["range"]["end"] == CAL[-6]
    assert seen[0] == seen[1] == (20 * len(INSTS), CAL[-25], CAL[-6])


def test_gate_pair_is_pending_without_mature_overlap(cfg, monkeypatch):
    from app.services.production import evaluate as evaluate_mod

    monkeypatch.setattr(evaluate_mod, "evaluate_pred_frame", lambda *a, **k: pytest.fail("must not evaluate"))
    g = evolve.gate_pair(cfg, _pred(0), _pred(1, dates=CAL[-4:]), {})
    assert g["promote"] is False and g["reason"].startswith("pending:insufficient_sample")


def _challenger_env(cfg, monkeypatch, passing: set[str]):
    signals = Path(cfg["paths"]["signal_dir"])
    for i, name in enumerate(("pred_a360.pkl", "pred_rolling_lgb.pkl")):
        _dump(signals / name, _pred(10 + i))
    before = (signals / "pred_latest.pkl").read_bytes()

    def _gate(_cfg, champion, challenger, _evo):
        key = "alpha360" if challenger.equals(ch._load_pred(signals / "pred_a360.pkl")) else "rolling_lgb"
        ok = key in passing
        return {"promote": ok, "reason": "test_pass" if ok else "reject:test", "long": None,
                "short": {"status": "ok", "champion": _ev(0.01), "challenger": _ev(0.03 if ok else 0.0)}}

    monkeypatch.setattr(ch, "gate_pair", _gate)
    return lambda: (signals / "pred_latest.pkl").read_bytes() == before and not (signals / "CURRENT.json").exists()


def test_best_of_several_challengers_on_one_window_is_research_only(cfg, monkeypatch):
    live_untouched = _challenger_env(cfg, monkeypatch, passing={"alpha360", "rolling_lgb"})
    out = ch.run_signal_challengers(cfg, names=["alpha360", "rolling_lgb"])
    assert out["n_compared"] == 2
    assert out["decision"] == "research_only" and out["research_winner"] in {"alpha360", "rolling_lgb"}
    assert live_untouched()


def test_sole_passing_bare_signal_is_only_a_candidate(cfg, monkeypatch):
    live_untouched = _challenger_env(cfg, monkeypatch, passing={"alpha360"})
    out = ch.run_signal_challengers(cfg, names=["alpha360"])
    assert out["n_compared"] == 1 and out["decision"] == "candidate_ready"
    assert out["candidate"] == "alpha360" and out["candidate_path"].endswith("pred_a360.pkl")
    assert live_untouched()


def test_label_ab_never_rewrites_the_production_label(cfg, monkeypatch):
    signals = Path(cfg["paths"]["signal_dir"])
    ics = {"RET1": 0.01, "RET5": 0.02, "RET20": 0.05}
    current = {}

    def _train(cfg, *, label, **_k):
        current["name"] = label["name"]
        _dump(signals / "pred_a158.pkl", _pred(hash(label["name"]) % 1000))
        return {"asof": CAL[-1], "n_rows": 1, "signal_path": str(signals / "pred_a158.pkl")}

    gates = []

    def _gate(econ_cfg, champion, challenger, evo):
        gates.append(econ_cfg["label"]["name"])
        return {"promote": True, "reason": "test_pass", "long": None, "short": {"status": "ok"}}

    monkeypatch.setattr(label_ab, "train_and_publish", _train)
    monkeypatch.setattr(label_ab, "recent_window_bounds", lambda *a, **k: (CAL[0], CAL[-6]))
    monkeypatch.setattr(label_ab, "evaluate_pred_frame", lambda *a, **k: _ev(ics[current["name"]]))
    monkeypatch.setattr(label_ab, "gate_pair", _gate)
    monkeypatch.setattr(label_ab, "state_path", lambda _c, name: Path(cfg["paths"]["state_dir"]) / name)

    before = json.dumps(cfg, sort_keys=True)
    out = label_ab.run_label_ab(cfg)
    assert out["winner"]["name"] == "RET20"
    assert out["decision"] == "research_winner"
    assert out["evidence"].startswith("research:selected_among_3_labels")
    assert gates == ["RET5"]
    assert json.dumps(cfg, sort_keys=True) == before
    assert not hasattr(label_ab, "_write_label")


def test_champion_guard_keeps_live_when_comparison_is_pending(cfg, monkeypatch):
    snap = Path(cfg["paths"]["state_dir"]) / "champion_snapshot"
    _dump(snap / "pred_latest.pkl", _pred(5))
    monkeypatch.setattr(evolve, "restore_champion", lambda cfg, **k: pytest.fail("must not restore on pending"))
    monkeypatch.setattr(evolve, "snapshot_champion", lambda cfg: pytest.fail("must not re-snapshot on pending"))
    monkeypatch.setattr(evolve, "gate_pair", lambda *a, **k: {
        "promote": False, "reason": "pending:insufficient_sample:x", "long": None,
        "short": {"status": "pending", "reason": "insufficient_sample:x"}})
    out = evolve.keep_stronger_champion(cfg)
    assert out["decision"] == "keep_live" and out["reason"].startswith("pending:")


def test_legacy_champion_snapshot_is_refreshed_only_when_it_is_the_live_bundle(cfg):
    from app.services.production import publication as pub

    signals = Path(cfg["paths"]["signal_dir"])
    (signals / "models").mkdir()
    (signals / "models" / "a.pkl").write_bytes(b"a")
    meta = {"label": cfg["label"], "ensemble_weights": {"a": 1.0}, "ensemble_norm": "zscore", "ensemble_ema_span": 1}
    pub.publish_release(cfg, _pred(0), meta, producer="online_update")
    snap = Path(cfg["paths"]["state_dir"]) / "champion_snapshot"
    (snap / "models").mkdir(parents=True)
    (snap / "models" / "a.pkl").write_bytes(b"a")
    (snap / "pred_latest.meta.json").write_text(json.dumps(meta))
    assert evolve._refresh_champion(cfg, CAL[-1]).equals(evolve._live_replay_pred(cfg))
    (snap / "models" / "a.pkl").write_bytes(b"b")
    with pytest.raises(FileNotFoundError, match="no release"):
        evolve._refresh_champion(cfg, CAL[-1])


def test_challenger_retrain_gates_against_the_champion_frozen_before_training(cfg, monkeypatch):
    from app.services.production import train_ensemble as te

    signals = Path(cfg["paths"]["signal_dir"])
    frozen = pickle.loads((signals / "pred_latest.pkl").read_bytes())

    def _train(cfg, publish=True, **_k):
        assert publish is False
        from app.services.production.candidates import stage

        _dump(signals / "pred_latest.pkl", _pred(99))
        models = signals.parent / "staged_models"
        models.mkdir()
        (models / "a.pkl").write_bytes(b"a")
        return stage(cfg, _pred(7), {"trained_models": ["a"], "label": cfg["label"]}, source="retrain",
                     models=models)

    seen = {}

    def _gate(_cfg, champion, challenger, _evo):
        seen["champion"], seen["challenger"] = champion, challenger
        return {"promote": False, "reason": "pending:icir_undefined", "long": None,
                "short": {"status": "ok", "champion": _ev(0.01, None), "challenger": _ev(0.02)}}

    monkeypatch.setattr(te, "train_and_publish", _train)
    monkeypatch.setattr(evolve, "gate_pair", _gate)
    monkeypatch.setattr(evolve, "snapshot_champion", lambda cfg: {"ok": True})
    monkeypatch.setattr(evolve, "restore_champion", lambda cfg: pytest.fail("challenger never touched live"))
    from app.services.production import universe

    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)
    out = evolve.run_challenger_retrain(cfg, force=True)
    assert seen["champion"].equals(frozen)
    assert seen["challenger"].equals(_pred(7))
    assert out["decision"] == "kept_champion" and out["gate_reason"] == "pending:icir_undefined"
    assert out["live_untouched"] is True


@pytest.mark.parametrize("delta", [-0.01, 0.0, 0.01, 0.02])
def test_long_icir_rule_boundaries(delta):
    from app.services.production.evolve import _evo_cfg, gate_criteria

    base, cand = _ev(0.02, 0.3), _ev(0.03, 0.3 + delta)

    def rule(**kw):
        evo = _evo_cfg({"evolution": kw})
        rows = gate_criteria(_ev(0.02, 0.3), _ev(0.03, 0.4), evo, champion_long_ev=base, challenger_long_ev=cand)
        return next(r for r in rows if r["name"] == "long_icir_lift")

    lift = rule(promote_long_icir_lift=0.02, long_icir_rule="lift")
    assert lift["result"] == ("pass" if delta >= 0.02 else "fail") and lift["source"] == "config:promote_long_icir_lift"
    drop = rule(promote_long_max_icir_drop=0.02, long_icir_rule="noninferiority")
    assert drop["result"] == "pass" and drop["kind"] == "noninferiority"
    vague = rule(promote_long_icir_lift=0.02)
    assert vague["result"] == "missing" and "ambiguous:long_icir" in vague["detail"]


def test_invalid_gate_values_are_configuration_errors():
    from app.services.production.evolve import _evo_cfg, gate_rules

    for kw in ({"promote_long_max_ic_drop": -0.01}, {"promote_min_ic_lift": True}, {"promote_min_icir_lift": float("nan")},
               {"long_icir_rule": "either"}):
        assert gate_rules(_evo_cfg({"evolution": kw}))["errors"]
    zero = gate_rules(_evo_cfg({"evolution": {"promote_min_ic_lift": 0}}))["rules"]["ic_lift"]
    assert zero["limit"] == 0 and zero["source"] == "config:promote_min_ic_lift"
