from app.services.production.universe import is_tradeable


def test_main_board_tradeable():
    cfg = {"market": {"exclude_prefixes": ["300", "301", "688", "689"]}}
    assert is_tradeable("SH600519", cfg)
    assert is_tradeable("SZ000657", cfg)
    assert not is_tradeable("SZ300750", cfg)
    assert not is_tradeable("SH688008", cfg)


def test_average_ensemble_single():
    import pandas as pd
    from app.services.production.train_ensemble import average_ensemble

    idx = pd.MultiIndex.from_product(
        [pd.to_datetime(["2026-01-02"]), ["SH600000", "SH600001"]],
        names=["datetime", "instrument"],
    )
    df = pd.DataFrame({"score": [1.0, 2.0]}, index=idx)
    out = average_ensemble({"lightgbm": df})
    assert list(out["score"]) == [1.0, 2.0]
