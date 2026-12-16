from app.services.production.hyperparam import LGB_OVERLAY_KEYS
from app.services.production.portfolio_run import latest_holdings
from app.services.production.universe import is_tradeable


def test_overlay_keys_cover_optuna_best():
    best = {
        "colsample_bytree": 0.77,
        "learning_rate": 0.14,
        "subsample": 0.99,
        "lambda_l1": 10.0,
        "lambda_l2": 1.5,
        "max_depth": 7,
        "num_leaves": 252,
    }
    assert set(best) <= set(LGB_OVERLAY_KEYS)


def test_latest_holdings_filters_main_board():
    cfg = {"market": {"exclude_prefixes": ["300", "301", "688", "689"]}}
    positions = {
        "2026-12-10": {
            "position": {
                "cash": 1.0,
                "now_account_value": 100.0,
                "SH600183": {"weight": 0.03, "amount": 10, "price": 1.2, "count_day": 4},
                "SZ300308": {"weight": 0.04, "amount": 8, "price": 2.0, "count_day": 3},
                "SZ002353": {"weight": 0.02, "amount": 9, "price": 1.1, "count_day": 2},
            }
        }
    }
    out = latest_holdings(positions, cfg, topn=10, resolve_names=False)
    insts = [r["instrument"] for r in out["holdings"]]
    assert insts == ["SH600183", "SZ002353"]
    assert is_tradeable("SH600183", cfg)
    assert out["asof"] == "2026-12-10"
    assert out["n_holdings"] == 2
