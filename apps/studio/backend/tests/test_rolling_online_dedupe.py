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
    m.studio_identity = ro._rolling_identity(cfg, ro._build_rolling_task(cfg, CAL[-1]))
    ro._stamp_history(cfg, m)
    monkeypatch.setattr(ro, "_recorders", lambda mgr: [
        {"experiment": "e", "recorder": "r", "status": "FINISHED", "segments": {"test": ["2025-12-30", "2025-12-31"]}}])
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


def _market(root: Path, days: list[str], codes: list[str]) -> None:
    import numpy as np

    rng = np.random.default_rng(5)
    (root / "calendars").mkdir(parents=True)
    (root / "instruments").mkdir()
    (root / "calendars" / "day_future.txt").write_text("\n".join(days) + "\n")
    for pool in ("all", "csi300"):
        (root / "instruments" / f"{pool}.txt").write_text("".join(f"{c}\t{days[0]}\t{days[-1]}\n" for c in codes))
    n = len(days)
    for c in codes:
        ret = rng.normal(0, 0.01, n)
        close = 10 * np.cumprod(1 + ret)
        vol = 1e6 * np.exp(rng.normal(0, 0.2, n))
        d = root / "features" / c.lower()
        d.mkdir(parents=True)
        for k, v in {"close": close, "open": close * 0.999, "high": close * 1.01, "low": close * 0.99,
                     "vwap": close, "factor": np.ones(n), "volume": vol, "amount": vol * close * 0.1,
                     "change": ret}.items():
            np.concatenate([[0.0], v]).astype("<f4").tofile(d / f"{k}.day.bin")


def _live_state(cfg) -> dict[str, bytes]:
    sig = Path(cfg["paths"]["signal_dir"])
    return {str(f.relative_to(sig)): f.read_bytes() for f in sig.rglob("*") if f.is_file()}


def test_incremental_resume_matches_a_full_run_and_refuses_changed_inputs(tmp_path, monkeypatch):
    import copy

    import numpy as np

    from app.services.production import factor_promote
    from app.services.production import publication as pub

    monkeypatch.setattr(factor_promote, "load_extra_features", lambda c, names=None: [])
    monkeypatch.setenv("STUDIO_QLIB_KERNELS", "1")
    import os

    from qlib.config import C

    exp = C.__dict__["_default_config"]["exp_manager"]["kwargs"]
    monkeypatch.setitem(exp, "uri", exp["uri"])
    for k in ("MLFLOW_TRACKING_URI", "QLIB_MLFLOW_URI"):
        monkeypatch.setenv(k, os.environ.get(k, exp["uri"]))
    days = [d for d in pd.bdate_range("2025-01-06", periods=200).strftime("%Y-%m-%d") if d != "2025-05-01"]
    codes = [f"SH6000{i:02d}" for i in range(6)]
    prov = tmp_path / "cn"
    _market(prov, days, codes)

    def conf(name: str) -> dict:
        base = tmp_path / name
        paths = {k: str(base / k) for k in ("signal_dir", "state_dir", "report_dir")}
        for v in paths.values():
            Path(v).mkdir(parents=True)
        return {"paths": {**paths, "provider_uri": str(prov), "mlflow_uri": f"file:{base / 'mlruns'}"},
                "research_run": {"run_id": name}, "label": {"expression": RET5, "name": "RET5"},
                "market": {"instruments": "csi300"},
                "segments": {"train": [days[60], days[110]], "valid": [days[111], days[140]],
                             "test_start": days[141]},
                "capabilities": {"rolling_online": {"rolling_step": 10, "model": {
                    "class": "LinearModel", "module_path": "qlib.contrib.model.linear",
                    "kwargs": {"estimator": "ridge", "alpha": 1.0}}}}}

    def upto(n: int) -> None:
        (prov / "calendars" / "day.txt").write_text("\n".join(days[:n]) + "\n")

    inc = conf("inc")
    upto(160)
    sig = Path(inc["paths"]["signal_dir"])
    (sig / "models").mkdir()
    (sig / "models" / "m.pkl").write_bytes(b"live")
    idx = pd.MultiIndex.from_product([pd.to_datetime([days[159]]), codes], names=["datetime", "instrument"])
    pub.publish_release(inc, pd.DataFrame({"score": 0.1}, index=idx), {}, producer="t")
    live = _live_state(inc)

    first = ro.run_rolling_online(inc, mode="first")
    assert first["ok"], first
    upto(175)
    again = ro.run_rolling_online(inc)
    assert again["ok"] and again["n_tasks"] > first["n_tasks"], again
    resumed = pd.read_pickle(ro.signal_path(inc))
    assert not resumed.index.has_duplicates
    assert str(resumed.index.get_level_values("datetime").max().date()) == days[174]
    assert ro.run_rolling_online(inc)["ok"]
    pd.testing.assert_frame_equal(pd.read_pickle(ro.signal_path(inc)), resumed)

    full = conf("full")
    assert ro.run_rolling_online(full, mode="first")["ok"]
    whole = pd.read_pickle(ro.signal_path(full))
    pd.testing.assert_frame_equal(resumed, whole, check_exact=False, rtol=1e-4, atol=1e-5)

    rows = json.loads((ro.research_dir(inc) / "recorders.json").read_text())["tasks"]
    for r in rows:
        s = {k: [days.index(x) for x in v] for k, v in r["segments"].items()}
        assert s["train"][1] + 5 < s["valid"][0] and s["valid"][1] + 5 < s["test"][0]
    assert ro._task_problem(inc, [rows[0], *rows[2:]], resumed).startswith("task_gap")
    assert ro._task_problem(inc, [], resumed) == "no_tasks"

    other = copy.deepcopy(inc)
    other["capabilities"]["rolling_online"]["rolling_step"] = 20
    assert "identity_mismatch:rolling_step" in ro.run_rolling_online(other)["error"]

    from qlib.workflow.online.manager import OnlineManager

    saved = ro._manager_path(inc).read_bytes()
    with monkeypatch.context() as p:
        p.setattr(OnlineManager, "routine", lambda self: (_ for _ in ()).throw(RuntimeError("interrupted")))
        with pytest.raises(RuntimeError, match="interrupted"):
            ro.run_rolling_online(inc)
    assert ro._manager_path(inc).read_bytes() == saved

    f = prov / "features" / codes[0].lower() / "close.day.bin"
    v = np.fromfile(f, "<f4")
    v[100] *= 1.01
    v.tofile(f)
    assert "identity_mismatch:data_version" in ro.run_rolling_online(inc)["error"]
    assert ro._manager_path(inc).read_bytes() == saved
    pd.testing.assert_frame_equal(pd.read_pickle(ro.signal_path(inc)), resumed)
    assert _live_state(inc) == live
