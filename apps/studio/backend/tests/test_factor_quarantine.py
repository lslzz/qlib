from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from app.services.production.factor_promote import (
    load_extra_features,
    promote_accepted_factors,
    quarantine_reason,
    quarantined_factors,
)

FACTORS = [
    {"name": "neg_turn_z", "expression": "0-($volume-Mean($volume, 20))/(Std($volume, 20)+1e-12)"},
    {"name": "amt_turn_z_20", "expression": "0-($amount-Mean($amount, 20))/(Std($amount, 20)+1e-12)"},
    {"name": "amountish", "expression": "Mean($vwap, 5)"},
]


def _cfg(tmp_path: Path, **caps) -> dict:
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    (state / "promoted_factors.yaml").write_text(
        yaml.safe_dump({"version": 2, "factors": FACTORS, "parked": ["amt_turn_z_20"]}, sort_keys=False),
        encoding="utf-8",
    )
    return {
        "paths": {"state_dir": str(state), "signal_dir": str(tmp_path / "signals")},
        "capabilities": {"factor_promote": {"enabled": True, "use_promoted_handler": True, **caps}},
    }


def test_parked_factor_stays_out_of_new_training(tmp_path):
    cfg = _cfg(tmp_path)
    assert [f["name"] for f in load_extra_features(cfg)] == ["neg_turn_z", "amountish"]
    assert [q["reason"] for q in quarantined_factors(cfg)] == ["parked"]


def test_field_quarantine_excludes_new_training_even_if_also_parked(tmp_path):
    cfg = _cfg(tmp_path, quarantine_fields=["amount"])
    assert [f["name"] for f in load_extra_features(cfg)] == ["neg_turn_z", "amountish"]
    assert quarantined_factors(cfg) == [
        {"name": "amt_turn_z_20", "expression": FACTORS[1]["expression"], "reason": "quarantined_field:$amount"}
    ]


def test_name_quarantine(tmp_path):
    cfg = _cfg(tmp_path, quarantine_names=["neg_turn_z"])
    assert [f["name"] for f in load_extra_features(cfg)] == ["amountish"]


def test_field_match_is_token_exact():
    cfg = {"capabilities": {"factor_promote": {"quarantine_fields": ["$amount"]}}}
    assert quarantine_reason(cfg, "x", "Mean($amountx, 5)") is None
    assert quarantine_reason(cfg, "x", "Mean($amount,5)") == "quarantined_field:$amount"


def test_pinned_frozen_model_keeps_its_columns_in_order(tmp_path):
    cfg = _cfg(tmp_path, quarantine_fields=["amount"])
    got = load_extra_features(cfg, names=["amt_turn_z_20", "neg_turn_z"])
    assert [f["name"] for f in got] == ["amt_turn_z_20", "neg_turn_z"]


def test_pinned_missing_name_raises_instead_of_shrinking_dims(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError, match="gone_factor"):
        load_extra_features(cfg, names=["neg_turn_z", "gone_factor"])


def test_promotion_skips_quarantined_expression(tmp_path):
    cfg = _cfg(tmp_path, quarantine_fields=["amount"])
    accepted = [
        {"name": "amt_new", "expression": "Mean($amount, 5)/Mean($amount, 20)", "passed": True},
        {"name": "close_new", "expression": "Mean($close, 5)/Mean($close, 20)-1", "passed": True},
    ]
    (Path(cfg["paths"]["state_dir"]) / "accepted_factors.json").write_text(json.dumps(accepted), encoding="utf-8")
    res = promote_accepted_factors(cfg, all_accepted=True)
    assert res["added"] == ["close_new"]
    assert {s["name"]: s["reason"] for s in res["skipped"]}["amt_new"] == "quarantined_field:$amount"


def test_requarantine_after_freeze_is_reported(tmp_path):
    from app.services.production.factor_contract import validate_factor
    from app.services.production.factor_promote import factor_states, frozen_feature_problems

    cfg = _cfg(tmp_path)
    ids = {f["name"]: validate_factor(f["expression"]).factor_id for f in FACTORS[:2]}
    assert frozen_feature_problems(cfg, ids) == []
    cfg["capabilities"]["factor_promote"]["quarantine_ids"] = [ids["amt_turn_z_20"]]
    assert frozen_feature_problems(cfg, ids) == [f"amt_turn_z_20:quarantined_id:{ids['amt_turn_z_20']}"]
    assert frozen_feature_problems(cfg, {"neg_turn_z": "f1-other"}) == ["neg_turn_z:identity_mismatch"]
    states = {r["name"]: r["state"] for r in factor_states(cfg, {"extra_features": ["neg_turn_z"]})}
    assert states == {"neg_turn_z": "in_model", "amt_turn_z_20": "quarantined", "amountish": "registered"}
