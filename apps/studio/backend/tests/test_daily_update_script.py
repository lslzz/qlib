"""End-to-end run of daily_cn_data_update.sh in a throwaway QLIB_ROOT with a stubbed curl."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
import shutil
import subprocess
import sys
import tarfile
from datetime import date
from pathlib import Path

import pytest
import yaml
from test_data_audit import _make_provider

STUDIO = Path(__file__).resolve().parents[2]
SCRIPT = STUDIO / "scripts" / "daily_cn_data_update.sh"
TAG = "2026-12-27"

FAKE_CURL = r"""#!/usr/bin/env bash
out=""; prev=""
for a in "$@"; do
  [[ "$prev" == "-o" ]] && out="$a"
  prev="$a"
done
url="${@: -1}"
echo "$url" >> "$FAKE_CURL_LOG"
case "$url" in
  *api.github.com*)
    [[ "$FAKE_API" == "fail" ]] && exit 22
    printf '{"tag_name":"%s","assets":[{"name":"qlib_bin.tar.gz","browser_download_url":"https://github.com/x/releases/download/%s/qlib_bin.tar.gz"}]}' \
      "$FAKE_TAG" "$FAKE_TAG" > "$out"; exit 0 ;;
  *ghfast*|*ghproxy*) exit 6 ;;
  */releases/latest) printf 'https://github.com/x/releases/tag/%s' "$FAKE_TAG"; exit 0 ;;
esac
if [[ "$FAKE_MODE" == "fail" ]]; then
  head -c 100 /dev/zero >> "$out"; exit 28
fi
cp "$FAKE_TAR" "$out"
"""


def _provider(root: Path, *, patched: int = 0, drop_days: int = 0) -> str:
    days = _make_provider(root, patched=patched)
    shutil.copy(root / "instruments" / "csi300.txt", root / "instruments" / "csi800.txt")
    if drop_days:
        cal = root / "calendars" / "day.txt"
        cal.write_text("\n".join(days[:-drop_days]) + "\n", encoding="utf-8")
        return days[-drop_days - 1]
    return days[-1]


@pytest.fixture()
def sandbox(tmp_path):
    root = tmp_path / "root"
    (root / "apps" / "studio").mkdir(parents=True)
    for name in ("scripts", "backend"):
        (root / "apps" / "studio" / name).symlink_to(STUDIO / name)
    yamls = [
        root / "examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158_latest.yaml",
        root / "apps/studio/configs/qlib_templates/lightgbm_Alpha158_latest.yaml",
    ]
    for y in yamls:
        y.parent.mkdir(parents=True, exist_ok=True)
        y.write_text("end_time: 2026-01-01\n", encoding="utf-8")
    live = root / ".qlib" / "qlib_data" / "cn_data"
    live_end = _provider(live, drop_days=2)
    (live / "LIVE_MARKER").write_text("old", encoding="utf-8")
    state = root / ".qlib" / "update_state"
    state.mkdir(parents=True)
    (state / "last_release_tag").write_text("2026-12-14\n", encoding="utf-8")

    conf = yaml.safe_load(Path(os.environ["QLIB_STUDIO_PIPELINE_CONFIG"]).read_text())
    prod = root / "apps/studio/storage/production"
    conf["paths"].update(signal_dir=str(prod / "signals"), report_dir=str(prod / "reports"),
                         state_dir=str(prod / "state"), qlib_root=str(root), provider_uri=str(live))
    conf.pop("ops", None)
    conf_path = tmp_path / "pipeline.yaml"
    conf_path.write_text(yaml.safe_dump(conf))
    hooks: list[str] = []

    class Hook(BaseHTTPRequestHandler):
        def do_POST(self):
            hooks.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Hook)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "curl").write_text(FAKE_CURL, encoding="utf-8")
    (stub / "curl").chmod(0o755)

    def run(
        *args: str, release: Path | None = None, mode: str = "ok", api: str = "ok"
    ) -> subprocess.CompletedProcess:
        env = {
            **os.environ,
            "QLIB_ROOT": str(root),
            "QLIB_VENV": str(Path(sys.executable).parents[1]),
            "PATH": f"{stub}:{os.environ['PATH']}",
            "QLIB_RELEASE_MIN_CODES": "1",
            "QLIB_DATA_ALERT_WEBHOOK_URL": f"http://127.0.0.1:{server.server_port}/feishu.cn",
            "QLIB_STUDIO_PIPELINE_CONFIG": str(conf_path),
            "MAX_WAIT_SEC": "5", "POLL_SEC": "0.2",
            "FAKE_TAG": TAG,
            "FAKE_TAR": str(release or ""),
            "FAKE_MODE": mode,
            "FAKE_API": api,
            "FAKE_CURL_LOG": str(tmp_path / "curl.log"),
        }
        return subprocess.run(
            ["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=300
        )

    def make_release(**kw) -> tuple[Path, str]:
        src = tmp_path / f"src_{len(list(tmp_path.glob('src_*')))}"
        end = _provider(src, **kw)
        tar = tmp_path / f"{src.name}.tar.gz"
        with tarfile.open(tar, "w:gz") as t:
            t.add(src, arcname="qlib_bin")
        return tar, end

    yield {"hooks": hooks, "prod": prod, "root": root, "live": live, "live_end": live_end, "state": state, "yamls": yamls,
           "run": run, "make_release": make_release, "tmp": tmp_path}
    server.shutdown()


def _cal_end(root: Path) -> str:
    return (root / "calendars" / "day.txt").read_text().split()[-1]


def _status(sb) -> dict:
    return json.loads((sb["state"] / "data_update_status.json").read_text())


WEEKDAY = date.today().weekday() < 5


def test_good_release_is_installed_without_sina_patch(sandbox):
    tar, end = sandbox["make_release"]()
    p = sandbox["run"]("--data-only", release=tar)
    assert p.returncode == 0, p.stdout + p.stderr
    assert _cal_end(sandbox["live"]) == end
    assert not (sandbox["live"] / "LIVE_MARKER").exists()
    assert (sandbox["state"] / "last_release_tag").read_text().strip() == TAG
    assert (sandbox["state"] / "last_release_calendar_end").read_text().strip() == end
    assert list(sandbox["live"].parent.glob("cn_data.bak_*"))
    assert all(f"end_time: {end}" in y.read_text() for y in sandbox["yamls"])
    assert "patch_cn_data_today_scaled" not in p.stdout and "sina scaled patch" not in p.stdout
    if WEEKDAY:
        assert _status(sandbox)["status"] == "stale"
        hook = "".join(sandbox["hooks"])
        assert "数据停更" in hook and "msg_type" in hook


def test_download_failure_keeps_live_and_resumes_on_retry(sandbox):
    tar, end = sandbox["make_release"]()
    p = sandbox["run"]("--data-only", mode="fail")
    assert p.returncode == 0, p.stdout + p.stderr
    assert (sandbox["live"] / "LIVE_MARKER").exists()
    assert _cal_end(sandbox["live"]) == sandbox["live_end"]
    part = sandbox["root"] / ".qlib" / "update_workdir" / f"qlib_bin_{TAG}.tar.gz.part"
    assert part.exists() and part.stat().st_size > 0
    assert "sina scaled patch" not in p.stdout
    if WEEKDAY:
        assert _status(sandbox)["reason"] == f"download_failed:{TAG}"

    p2 = sandbox["run"]("--retry-release", "--data-only", release=tar)
    assert p2.returncode == 0, p2.stdout + p2.stderr
    assert "resume from 100 bytes" in p2.stdout
    assert _cal_end(sandbox["live"]) == end


def test_rate_limited_api_falls_back_to_release_redirect(sandbox):
    tar, end = sandbox["make_release"]()
    p = sandbox["run"]("--data-only", release=tar, api="fail")
    assert p.returncode == 0, p.stdout + p.stderr
    assert f"latest tag={TAG}" in p.stdout
    assert _cal_end(sandbox["live"]) == end


def test_retry_release_is_noop_when_up_to_date(sandbox):
    (sandbox["state"] / "last_release_tag").write_text(TAG + "\n", encoding="utf-8")
    p = sandbox["run"]("--retry-release", "--data-only")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "no new release installed (up_to_date)" in p.stdout
    assert (sandbox["live"] / "LIVE_MARKER").exists()


def test_contract_violating_release_is_rejected(sandbox):
    tar, _ = sandbox["make_release"](patched=3)
    p = sandbox["run"]("--data-only", release=tar)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "install rc=3" in p.stdout
    assert (sandbox["live"] / "LIVE_MARKER").exists()
    assert (sandbox["state"] / "last_release_tag").read_text().strip() == "2026-12-14"
    assert not list(sandbox["live"].parent.glob("cn_data.incoming_*"))


def test_publish_failure_keeps_exit_code_and_alerts(sandbox, tmp_path):
    studio = sandbox["root"] / "apps/studio"
    (studio / "scripts").unlink()
    (studio / "scripts").mkdir()
    for f in (STUDIO / "scripts").iterdir():
        if f.name != "production_pipeline.py":
            (studio / "scripts" / f.name).symlink_to(f)
    (studio / "scripts/production_pipeline.py").write_text("raise SystemExit(3)\n")
    script = studio / "scripts/daily_cn_data_update.sh"
    script.unlink()
    shutil.copy(SCRIPT, script)
    p = sandbox["run"]("--skip-github")
    assert p.returncode == 3, p.stdout
    assert "==== failed (evolve-daily exit 3)" in p.stdout and "==== done" not in p.stdout
    assert any("日更未发布新信号" in h for h in sandbox["hooks"])
    job = json.loads((sandbox["prod"] / "state/ops/job_core.json").read_text())
    assert job["task"] == "daily" and job["exit_code"] == 3
    from app.services.production.ops_state import lock_held

    assert not lock_held(sandbox["prod"] / "state/.pipeline_cron.lock")
    assert len(list((studio / "logs").glob("daily_cn_data_update_*.log"))) == 1
