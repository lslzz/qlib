from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from app.services.production import time_contract as tc

RET5 = "Ref($close, -5) / Ref($close, -1) - 1"
CAL = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2022-01-03", "2025-12-31")]


def _idx(day: str) -> int:
    return CAL.index(day)


def _provider(tmp_path: Path) -> Path:
    root = tmp_path / "cn_data"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("\n".join(CAL) + "\n", encoding="utf-8")
    (root / "instruments").mkdir()
    (root / "instruments" / "all.txt").write_text(f"SH600000\t{CAL[0]}\t{CAL[-1]}\n", encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "expr,expected",
    [
        (RET5, (1, 5)),
        ("Ref($close, -2)/Ref($close, -1) - 1", (1, 2)),
        ("Ref($close,-20)/Ref($close,-1)-1", (1, 20)),
        ("Mean(Ref($close, -5), 3) / $close - 1", (5, 5)),
    ],
)
def test_label_offsets(expr, expected):
    assert tc.label_future_offsets(expr) == expected
    assert tc.strict_trunc_days(expr) == expected[1] + 1


@pytest.mark.parametrize("expr", ["Ref(Ref($close, -1), -2) / $close", "$close / Ref($close, 1) - 1"])
def test_unsupported_or_lookback_only_labels_are_rejected(expr):
    with pytest.raises(tc.TimeContractError):
        tc.label_future_offsets(expr)


def test_ret5_boundary_keeps_s_minus_6_and_drops_s_minus_5():
    s = _idx("2024-01-02")
    out = tc.strict_segments(
        CAL,
        {"train": ("2022-01-03", CAL[s - 1]), "valid": (CAL[s], "2024-06-28"), "test": ("2024-07-01", None)},
        max_future=5,
    )
    assert out["effective"]["train"][1] == CAL[s - 6]
    assert out["removed_sessions"]["train"] == 5
    assert out["requested"]["train"][1] == CAL[s - 1]
    assert out["effective"]["valid"][1] == CAL[_idx("2024-07-01") - 6]
    assert out["effective"]["test"] == ["2024-07-01", None]
    assert out["protocol"] == tc.PROTOCOL and out["trunc_days"] == 6
    assert tc.violations(CAL, out["effective"], max_future=5) == []

    leaky = dict(out["effective"], train=["2022-01-03", CAL[s - 5]])
    assert any("train->valid" in v for v in tc.violations(CAL, leaky, max_future=5))


def test_non_trading_boundaries_count_sessions_not_days():
    # 2024-12-31 is a Tuesday; the production test start 2025-01-01 is a holiday -> next session.
    cal = [d for d in CAL if d != "2025-01-01"]
    out = tc.strict_segments(
        cal,
        {"train": ("2022-01-01", "2023-12-31"), "valid": ("2024-01-01", "2024-12-31"),
         "test": ("2025-01-01", "2025-06-30")},
        max_future=5,
    )
    s = cal.index("2025-01-02")
    assert out["effective"]["test"][0] == "2025-01-02"
    assert out["effective"]["valid"][1] == cal[s - 6]
    assert out["effective"]["train"][0] == "2022-01-03"


def test_test_boundary_alone_is_not_enough():
    segs = {"train": ("2022-01-03", "2023-12-29"), "valid": ("2024-01-01", "2024-06-20"),
            "test": ("2024-07-01", None)}
    bad = tc.violations(CAL, segs, max_future=5)
    assert len(bad) == 1 and bad[0].startswith("train->valid")


def test_segment_emptied_by_truncation_fails_instead_of_widening():
    with pytest.raises(tc.TimeContractError, match="empty"):
        tc.strict_segments(
            CAL,
            {"train": ("2022-01-03", "2023-12-29"), "valid": ("2024-01-01", "2024-01-03"),
             "test": ("2024-01-04", None)},
            max_future=5,
        )


def test_enforce_tasks_trims_each_task():
    tasks = [
        {"dataset": {"kwargs": {"segments": {
            "train": (pd.Timestamp("2022-01-03"), pd.Timestamp(CAL[_idx("2024-01-01") - 5])),
            "valid": (pd.Timestamp("2024-01-01"), pd.Timestamp(CAL[_idx("2024-07-01") - 5])),
            "test": (pd.Timestamp("2024-07-01"), None),
        }}}}
    ]
    summary = tc.enforce_tasks_strict(CAL, tasks, max_future=5)
    segs = tasks[0]["dataset"]["kwargs"]["segments"]
    assert segs["train"][1] == pd.Timestamp(CAL[_idx("2024-01-01") - 6])
    assert segs["test"][1] is None
    assert summary["removed_sessions_total"] == {"train": 1, "valid": 1, "test": 0}
    assert tc.assert_tasks_strict(CAL, tasks, max_future=5) == 1


@pytest.fixture()
def qlib_on_synthetic(tmp_path):
    import qlib
    from qlib.constant import REG_CN

    provider = _provider(tmp_path)
    qlib.init(provider_uri=str(provider), region=REG_CN, kernels=1)
    return provider


RAW_SEGMENTS = {"train": ("2022-02-01", "2023-12-29"), "valid": ("2024-01-01", "2024-06-28"),
                "test": ("2024-07-01", "2025-06-30")}


def _template(*, strict: bool) -> dict:
    segs = RAW_SEGMENTS
    if strict:
        segs = {k: tuple(v) for k, v in tc.strict_segments(CAL, RAW_SEGMENTS, max_future=5)["effective"].items()}
    return {"model": {}, "dataset": {"class": "DatasetH", "module_path": "qlib.data.dataset", "kwargs": {
        "handler": {"class": "Alpha158", "module_path": "qlib.contrib.data.handler",
                    "kwargs": {"start_time": "2022-02-01", "end_time": "2025-06-30"}},
        "segments": dict(segs),
    }}}


def _gen(template: dict, trunc_days: int) -> list[dict]:
    from qlib.workflow.task.gen import RollingGen, task_generator

    return task_generator(template, RollingGen(step=40, rtype=RollingGen.ROLL_SD, trunc_days=trunc_days))


def test_official_rolling_trunc_leaks_and_test_only_guard_is_not_enough(qlib_on_synthetic):
    official = _gen(_template(strict=False), 5)
    assert len(official) > 3
    bad = tc.violations(CAL, official[0]["dataset"]["kwargs"]["segments"], max_future=5)
    assert any(b.startswith("valid->test") for b in bad) and any(b.startswith("train->valid") for b in bad)

    test_only = _gen(_template(strict=False), tc.strict_trunc_days(RET5))
    bad = tc.violations(CAL, test_only[0]["dataset"]["kwargs"]["segments"], max_future=5)
    assert [b.split(":")[0] for b in bad] == ["train->valid"]

    tc.enforce_tasks_strict(CAL, official, max_future=5)
    assert tc.assert_tasks_strict(CAL, official, max_future=5) == len(official)


def test_strict_template_with_strict_trunc_stays_strict_on_every_window(qlib_on_synthetic):
    tasks = _gen(_template(strict=True), tc.strict_trunc_days(RET5))
    assert len(tasks) > 3
    assert tc.assert_tasks_strict(CAL, tasks, max_future=5) == len(tasks)


def test_strict_rolling_mixin_trims_generated_tasks(monkeypatch):
    from app.services.production import dynamic_bench as db

    monkeypatch.setattr(db, "_qlib_calendar", lambda: CAL)

    class FakeRolling:
        horizon = 4

        def get_task_list(self):
            return [_leaky_task()]

    runner = db.strict_rolling_mixin(FakeRolling)()
    tasks = runner.get_task_list()
    assert tc.assert_tasks_strict(CAL, tasks, max_future=5) == 1
    assert runner.time_contract["max_future_sessions"] == 5


def _leaky_task() -> dict:
    return {"dataset": {"kwargs": {"segments": {
        "train": (pd.Timestamp("2022-01-03"), pd.Timestamp("2023-12-29")),
        "valid": (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-06-28")),
        "test": (pd.Timestamp("2024-07-01"), pd.Timestamp("2024-08-30")),
    }}}}


def _cfg(tmp_path: Path, provider: Path) -> dict:
    return {
        "paths": {"provider_uri": str(provider), "state_dir": str(tmp_path / "state"),
                  "signal_dir": str(tmp_path / "signals")},
        "market": {"instruments": "csi300", "train_instruments": "csi800", "benchmark": "SH000300"},
        "label": {"expression": RET5, "name": "RET5"},
        "segments": {"train": ["2022-01-03", "2023-12-31"], "valid": ["2024-01-01", "2024-12-31"],
                     "test_start": "2025-01-01"},
        "capabilities": {"dataset": "Alpha158", "dynamic_bench": {}},
    }


def test_build_handler_dataset_uses_effective_segments_for_fit_and_dataset(tmp_path, monkeypatch):
    from app.services.production import common, datasets, factor_promote

    provider = _provider(tmp_path)
    seen: dict = {}

    class FakeHandler:
        def __init__(self, **kw):
            seen["handler"] = kw

    class FakeDatasetH:
        def __init__(self, handler, segments):
            seen["segments"] = segments

    monkeypatch.setattr(common, "ensure_qlib", lambda cfg: None)
    monkeypatch.setattr(factor_promote, "load_extra_features", lambda cfg, names=None: [])
    import qlib.contrib.data.handler as qh
    import qlib.data.dataset as qd

    # Bind subclasses to the real Alpha158 before patching it, or they keep FakeHandler as base.
    import app.services.production.handlers  # noqa: F401

    monkeypatch.setattr(qh, "Alpha158", FakeHandler)
    monkeypatch.setattr(qd, "DatasetH", FakeDatasetH)

    built = datasets.build_handler_dataset(_cfg(tmp_path, provider), "2025-06-30")
    s_valid, s_test = _idx("2024-01-01"), _idx("2025-01-01")
    assert seen["handler"]["fit_end_time"] == CAL[s_valid - 6]
    assert seen["segments"] == {
        "train": ("2022-01-03", CAL[s_valid - 6]),
        "valid": ("2024-01-01", CAL[s_test - 6]),
        "test": ("2025-01-01", "2025-06-30"),
    }
    assert built["segments"]["valid"] == ["2024-01-01", CAL[s_test - 6]]
    assert built["time_contract"]["requested"]["train"] == ["2022-01-03", "2023-12-31"]
    assert built["time_contract"]["removed_sessions"]["train"] == 5


def test_rolling_conf_template_is_strict(tmp_path):
    from app.services.production import dynamic_bench as db

    provider = _provider(tmp_path)
    cfg = _cfg(tmp_path, provider)
    cfg["capabilities"]["dynamic_bench"] = {"segments": {
        "train": ["2022-01-03", "2023-12-31"], "valid": ["2024-01-01", "2024-06-30"],
        "test": ["2024-07-01", None]}}
    (tmp_path / "state").mkdir()
    conf = yaml.safe_load(db._write_rolling_conf(cfg, "2025-06-30", model="linear").read_text())
    segs = conf["task"]["dataset"]["kwargs"]["segments"]
    assert tc.violations(CAL, segs, max_future=5) == []
    assert segs["test"] == ["2024-07-01", "2025-06-30"]
    assert conf["task"]["dataset"]["kwargs"]["handler"]["kwargs"]["fit_end_time"] == segs["train"][1]


def test_rolling_online_template_and_generator_are_strict(tmp_path, monkeypatch):
    from app.services.production import factor_promote, hyperparam
    from app.services.production import rolling_online as ro

    provider = _provider(tmp_path)
    monkeypatch.setattr(factor_promote, "load_extra_features", lambda cfg, names=None: [])
    monkeypatch.setattr(hyperparam, "load_applied_lgb_kwargs", lambda cfg: {})
    task = ro._build_rolling_task(_cfg(tmp_path, provider), "2025-06-30")
    segs = task["dataset"]["kwargs"]["segments"]
    assert tc.violations(CAL, segs, max_future=5) == []
    assert task["dataset"]["kwargs"]["handler"]["kwargs"]["fit_end_time"] == segs["train"][1]


def _legacy_manager_pickle(path: Path, contract=None) -> None:
    from qlib.workflow.online.manager import OnlineManager

    manager = OnlineManager([])
    if contract is not None:
        manager.studio_time_contract = contract
    path.parent.mkdir(parents=True, exist_ok=True)
    manager.to_pickle(str(path))


@pytest.mark.parametrize("contract", [None, {"protocol": "legacy", "label": "x"}])
def test_rolling_online_routine_refuses_manager_from_other_contract(tmp_path, monkeypatch, contract):
    from app.services.production import rolling_online as ro

    cfg = _cfg(tmp_path, _provider(tmp_path))
    monkeypatch.setattr(ro, "ensure_qlib", lambda cfg: None)
    path = ro._manager_path(cfg)
    _legacy_manager_pickle(path, contract)
    before = path.read_bytes()

    out = ro.routine(cfg)

    assert out["ok"] is False
    assert out["error"].startswith("time_contract_mismatch")
    assert out["expected_contract"] == {"protocol": tc.PROTOCOL, "label": cfg["label"]["expression"], "hook": "strict_rolling_v1"}
    assert path.read_bytes() == before


def test_rolling_online_manager_contract_survives_pickle(tmp_path):
    from qlib.workflow.online.manager import OnlineManager

    from app.services.production import rolling_online as ro

    cfg = _cfg(tmp_path, _provider(tmp_path))
    path = tmp_path / "m.pkl"
    _legacy_manager_pickle(path, ro._manager_contract_id(cfg))
    assert OnlineManager.load(str(path)).studio_time_contract == ro._manager_contract_id(cfg)


def test_replace_dir_copy_swaps_whole_dir(tmp_path):
    from app.services.production.evolve import _replace_dir_copy

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / "a.pkl").write_bytes(b"new")
    (src / "manifest.json").write_text("{}")
    (dst / "old.pkl").write_bytes(b"old")
    _replace_dir_copy(src, dst)
    assert sorted(p.name for p in dst.iterdir()) == ["a.pkl", "manifest.json"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dst", "src"]


@pytest.mark.parametrize("label", [RET5, "Ref($close, -2)/Ref($close, -1) - 1", "Ref($close,-20)/Ref($close,-1)-1"])
def test_manifest_covers_rolling_entries_and_binds_identity(qlib_on_synthetic, tmp_path, monkeypatch, label):
    import json

    from qlib.workflow.task.gen import RollingGen, task_generator

    from app.services.production import dynamic_bench as db
    from app.services.production import factor_promote, hyperparam
    from app.services.production import rolling_online as ro

    cfg = _cfg(tmp_path, qlib_on_synthetic)
    cfg["label"] = {"expression": label, "name": "L"}
    cfg["capabilities"]["dynamic_bench"] = {"segments": {
        "train": ["2022-01-03", "2023-12-31"], "valid": ["2024-01-01", "2024-06-30"], "test": ["2024-07-01", None]}}
    cfg["segments"] = {"train": ["2022-02-01", "2023-12-31"], "valid": ["2024-01-01", "2024-12-31"],
                        "test_start": "2025-01-01"}
    (tmp_path / "state").mkdir()
    monkeypatch.setattr(factor_promote, "load_extra_features", lambda c, names=None: [])
    monkeypatch.setattr(hyperparam, "load_applied_lgb_kwargs", lambda c: {})
    far = tc.label_future_offsets(label)[1]
    log = tmp_path / "tasks.jsonl"
    task = ro._build_rolling_task(cfg, "2025-06-30")
    hook = ro.StrictRollingHook(far, str(log), ro._rolling_identity(cfg, task))
    tasks = task_generator(task, RollingGen(step=40, rtype=RollingGen.ROLL_SD,
                                            trunc_days=tc.strict_trunc_days(label), ds_extra_mod_func=hook))
    conf = yaml.safe_load(db._write_rolling_conf(cfg, "2025-06-30", model="linear").read_text())
    man = tc.task_manifest(CAL, [*tasks, conf["task"]], label=label, identity={"data_version": "a"})
    for row in man["tasks"]:
        e = row["effective"]
        assert row["label_available_on"]["train"] < e["valid"][0]
        assert row["label_available_on"]["valid"] < e["test"][0]
        assert row["fit_end"] <= e["train"][1]
    first = json.loads(log.read_text().splitlines()[0])
    assert first["data_version"].startswith("dv1-") and "requested" in first
    assert tc.task_manifest(CAL, [*tasks, conf["task"]], label=label,
                            identity={"data_version": "b"})["cache_key"] != man["cache_key"]
    bad = json.loads(json.dumps(conf["task"], default=str))
    bad["dataset"]["kwargs"]["handler"]["kwargs"]["fit_end_time"] = "2024-12-31"
    with pytest.raises(tc.TimeContractError, match="processors fit"):
        tc.task_manifest(CAL, [bad], label=label)
