from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from app.services.production import rolling_online as ro
from app.services.production import time_contract as tc
from app.services.production.rolling_online import _dedupe_signals


def test_dedupe_signals_keeps_newer_copy_of_overlapping_day():
    idx = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2026-12-16"), "SH600000"),
            (pd.Timestamp("2026-12-17"), "SH600000"),
            (pd.Timestamp("2026-12-17"), "SH600000"),
            (pd.Timestamp("2026-12-18"), "SH600000"),
        ],
        names=["datetime", "instrument"],
    )
    s = pd.Series([0.1, 0.2, 0.3, 0.4], index=idx)

    out = _dedupe_signals(s)

    assert not out.index.has_duplicates
    assert len(out) == 3
    assert out.loc[(pd.Timestamp("2026-12-17"), "SH600000")] == 0.3
    assert _dedupe_signals(None) is None

HOLIDAYS = {"2025-01-01", *pd.bdate_range("2025-01-28", "2025-02-04").strftime("%Y-%m-%d")}
CAL = [d for d in pd.bdate_range("2023-01-02", "2025-12-31").strftime("%Y-%m-%d") if d not in HOLIDAYS]
RET5 = "Ref($close, -5) / Ref($close, -1) - 1"


@pytest.fixture()
def cfg(tmp_path):
    prov = tmp_path / "cn_data"
    (prov / "calendars").mkdir(parents=True)
    (prov / "instruments").mkdir()
    (prov / "calendars/day.txt").write_text("\n".join(CAL) + "\n")
    (prov / "calendars/day_future.txt").write_text("\n".join(CAL) + "\n")
    (prov / "instruments/all.txt").write_text(f"SH600000\t{CAL[0]}\t{CAL[-1]}\n")
    for d in ("signals", "state", "reports"):
        (tmp_path / "production" / d).mkdir(parents=True)
    p = tmp_path / "production"
    return {"paths": {"provider_uri": str(prov), "signal_dir": str(p / "signals"), "state_dir": str(p / "state"),
                      "report_dir": str(p / "reports")},
            "label": {"expression": RET5}, "market": {"instruments": "csi300"},
            "segments": {"train": ["2023-02-01", "2023-12-29"], "valid": ["2024-01-01", "2024-12-31"],
                         "test_start": "2025-01-01"},
            "capabilities": {"rolling_online": {"rolling_step": 20}}}


def _files(cfg):
    return sorted(str(f) for k in ("signal_dir", "report_dir") for f in Path(cfg["paths"][k]).rglob("*"))


def test_every_generated_task_is_strict_with_matching_fit_window(cfg, monkeypatch):
    from app.services.production import factor_promote

    monkeypatch.setattr(factor_promote, "load_extra_features", lambda c, names=None: [])
    import qlib

    qlib.init(provider_uri=cfg["paths"]["provider_uri"], region="cn",
              exp_manager={"class": "MLflowExpManager", "module_path": "qlib.workflow.expm",
                           "kwargs": {"uri": f"file:{Path(cfg['paths']['state_dir']).parent / 'mlruns'}",
                                      "default_exp_name": "t"}})
    manager, *_ = ro._make_manager(cfg, "2025-06-30")
    strat = manager.strategies[0]
    tasks = strat.rg.generate(strat.task_template[0])
    assert len(tasks) > 3
    tasks = list(tasks) + list(strat.rg.gen_following_tasks(tasks[-1], pd.Timestamp("2025-09-30")))
    for t in tasks:
        segs = {k: [CAL.index(str(pd.Timestamp(x).date())) for x in v] for k, v in t["dataset"]["kwargs"]["segments"].items()}
        assert segs["train"][1] + 5 < segs["valid"][0] and segs["valid"][1] + 5 < segs["test"][0]
        h = t["dataset"]["kwargs"]["handler"]["kwargs"]
        assert (h["fit_start_time"], h["fit_end_time"]) == t["dataset"]["kwargs"]["segments"]["train"]
    logged = [json.loads(x) for x in (ro.research_dir(cfg) / "tasks.jsonl").read_text().splitlines()]
    assert len(logged) == len(tasks) and logged[0]["fit"] == logged[0]["train"]


def test_too_short_window_is_refused():
    class TA:
        cals = pd.to_datetime(CAL)

        def cal_interval(self, a, b):
            return 0

    class RG:
        ta, test_key = TA(), "test"

    task = {"dataset": {"kwargs": {"handler": {"kwargs": {"end_time": CAL[100]}}, "segments": {
        "train": (CAL[0], CAL[50]), "valid": (CAL[56], CAL[60]), "test": (CAL[60], CAL[70])}}}}
    with pytest.raises(tc.TimeContractError):
        ro.StrictRollingHook(5)(task, RG())


def test_no_manager_never_starts_training_implicitly(cfg, monkeypatch):
    monkeypatch.setattr(ro, "ensure_qlib", lambda c: None)
    monkeypatch.setattr(ro, "first_train", lambda c: pytest.fail("implicit first train"))
    out = ro.run_rolling_online(cfg)
    assert out["ok"] is False and out["error"].startswith("no_manager")
    cfg["capabilities"]["rolling_online"]["enabled"] = False
    assert ro.run_rolling_online(cfg, mode="first")["reason"] == "rolling_online_disabled"
    from app.services.production.challengers import _candidate_paths

    assert "rolling_online" not in _candidate_paths(cfg)


def test_repeat_inference_and_restore_stay_in_research_dir(cfg, monkeypatch):
    from qlib.workflow.online.manager import OnlineManager

    monkeypatch.setattr(ro, "ensure_qlib", lambda c: None)
    monkeypatch.setattr(ro, "filter_pred_tradeable", lambda pred, c: pred)
    idx = pd.MultiIndex.from_product([pd.to_datetime(["2025-12-30", "2025-12-31"]), ["SH600000"]],
                                     names=["datetime", "instrument"])
    m = OnlineManager([])
    m.studio_time_contract = ro._manager_contract_id(cfg)
    m.signals = pd.Series([0.1, 0.2], index=idx)
    m.marker = 1
    ro._save_manager(m, ro._manager_path(cfg))

    def fake_routine(self):
        self.marker += 1
        self.signals = pd.concat([self.signals, pd.Series([0.3], index=idx[1:])])

    monkeypatch.setattr(OnlineManager, "routine", fake_routine)
    for _ in range(2):
        assert ro.run_rolling_online(cfg)["ok"]
    pred = pd.read_pickle(ro.signal_path(cfg))
    assert len(pred) == 2 and pred["score"].iloc[-1] == 0.3
    meta = json.loads((ro.research_dir(cfg) / "meta.json").read_text())
    assert meta["usage"] == "research_candidate" and meta["published_live"] is False
    assert OnlineManager.load(str(ro._manager_path(cfg))).marker == 3
    assert ro.restore_previous_manager(cfg)["ok"]
    assert OnlineManager.load(str(ro._manager_path(cfg))).marker == 2
    assert _files(cfg) == []


def test_daily_online_ignores_rolling(monkeypatch):
    from app.services.production import online

    monkeypatch.setattr(ro, "routine", lambda *a, **k: pytest.fail("rolling on daily path"))
    monkeypatch.setattr(online, "need_retrain", lambda c: (True, "missing_signal"))

    def missing(c):
        raise FileNotFoundError("no models")

    monkeypatch.setattr(online, "update_online_pred", missing)
    monkeypatch.setattr(online, "_signal_age_days", lambda c: None)
    out = online.run_online_step({"online": {"prefer_rolling_online": True}})
    assert out["ok"] is False and out["online_decision"]["rolling_error"] == "rolling_isolated"
