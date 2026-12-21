"""Unit tests for isolated sequential heavy capabilities stages & 85% RAM cgroup guard."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from app.services.production.pipeline import _build_isolated_stage_cmd, _run_isolated_stage


def test_build_isolated_stage_cmd_with_and_without_systemd():
    cmd = _build_isolated_stage_cmd(
        ["train-alpha360", "--no-publish"],
        mem_high_pct=80,
        mem_max_pct=85,
        use_systemd_run=True,
    )
    assert cmd[0] == "systemd-run"
    assert "--user" in cmd and "--scope" in cmd
    assert "MemoryHigh=80%" in cmd
    assert "MemoryMax=85%" in cmd
    assert "MemorySwapMax=4G" in cmd
    assert cmd[-2:] == ["train-alpha360", "--no-publish"]

    plain = _build_isolated_stage_cmd(
        ["label-ab"],
        use_systemd_run=False,
    )
    assert plain[0] != "systemd-run"
    assert plain[-1] == "label-ab"


def test_alpha360_uses_configured_universe(monkeypatch):
    from app.services.production import train_ensemble as te

    captured = {}

    def _fake_train(cfg, **kw):
        captured.update(kw)
        return {"ok": True}

    monkeypatch.setattr(te, "train_and_publish", _fake_train)
    te.train_alpha360({"capabilities": {"alpha360": {"instruments": "csi300"}}}, publish=False)
    assert captured["dataset_kind"] == "Alpha360"
    assert captured["instruments"] == "csi300"
    assert captured["publish"] is False

    captured.clear()
    te.train_alpha360({"capabilities": {}}, publish=False)
    assert captured["instruments"] is None


def test_run_isolated_stage_reads_state_and_handles_oom_exit(tmp_path: Path, monkeypatch):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "last_train_a360.json").write_text(
        json.dumps({"ok": True, "dataset": "Alpha360"}),
        encoding="utf-8",
    )
    cfg = {
        "paths": {"state_dir": str(state_dir)},
        "evolution": {"capabilities_memory_high_pct": 80, "capabilities_memory_max_pct": 85},
    }

    # 1. Success path loads stage's persisted state JSON
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="ok", stderr=""),
    )
    res = _run_isolated_stage(["train-alpha360", "--no-publish"], cfg, state_file="last_train_a360.json")
    assert res["ok"] is True
    assert res["dataset"] == "Alpha360"

    # 2. Cgroup OOM kill (exit 137) raises clean message without crashing caller
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 137, stdout="", stderr="Killed"),
    )
    with pytest.raises(RuntimeError, match="85% RAM cgroup guard"):
        _run_isolated_stage(["train-alpha360", "--no-publish"], cfg, state_file="last_train_a360.json")
