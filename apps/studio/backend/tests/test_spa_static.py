from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import _REPORT_DIR, app
from app.spa import mount_spa

HTML = {"accept": "text/html,application/xhtml+xml"}
SCRIPT = Path(__file__).resolve().parents[2] / "scripts/deploy_frontend.sh"


def _build(d: Path, v: str) -> Path:
    (d / "assets").mkdir(parents=True)
    (d / "index.html").write_text(f"<html>{v}</html>")
    (d / "assets" / f"app-{v}.js").write_text(v)
    return d


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("QLIB_STUDIO_FRONTEND_DIST", str(_build(tmp_path / "dist", "v1")))
    (tmp_path / "secret.txt").write_text("s")
    with TestClient(app) as c:
        yield c


def test_pages_and_assets(client):
    for path in ("/", "/desk/positions"):
        r = client.get(path, headers=HTML)
        assert r.status_code == 200 and "v1" in r.text and r.headers["cache-control"] == "no-cache"
    r = client.get("/assets/app-v1.js")
    assert r.text == "v1" and "immutable" in r.headers["cache-control"]


def test_api_and_non_pages_keep_their_answers(client):
    r = client.get("/api/health", headers=HTML)
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
    assert client.get("/api/no-such-route", headers=HTML).status_code == 404
    assert client.get("/api", headers=HTML).status_code == 404
    assert client.get("/assets/missing.js", headers=HTML).status_code == 404
    assert client.get("/favicon.ico", headers=HTML).status_code == 404
    assert client.get("/desk").status_code == 404
    assert client.post("/", headers=HTML).status_code == 405
    for bad in ("/assets/..%2F..%2Fsecret.txt", "/%2e%2e/secret.txt"):
        assert client.get(bad).status_code == 404
    probe = _REPORT_DIR / "spa_probe.txt"
    probe.write_text("report")
    try:
        assert client.get("/api/production/artifacts/spa_probe.txt", headers=HTML).text == "report"
    finally:
        probe.unlink()


def test_missing_build_leaves_api_working(tmp_path, monkeypatch):
    monkeypatch.setenv("QLIB_STUDIO_FRONTEND_DIST", str(tmp_path / "none"))
    with TestClient(app) as c:
        assert c.get("/", headers=HTML).status_code == 404
        assert c.get("/openapi.json").status_code == 200


def test_release_switch_and_rollback(tmp_path):
    out = tmp_path / "front"
    _build(out / "releases/a", "a")
    _build(out / "releases/b", "b")
    os.symlink("releases/b", out / "current")
    os.symlink("releases/a", out / "previous")
    mini = FastAPI()
    mount_spa(mini, lambda: out / "current")
    c = TestClient(mini)
    assert "b" in c.get("/", headers=HTML).text
    assert c.get("/assets/app-a.js").text == "a"
    r = subprocess.run(["bash", str(SCRIPT), "rollback"], env={**os.environ, "QLIB_FRONTEND_RELEASES": str(out)},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert c.get("/", headers=HTML).text == "<html>a</html>"


def test_live_restart_on_isolated_port(tmp_path):
    import socket
    import sys
    import time
    import urllib.request

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "QLIB_STUDIO_FRONTEND_DIST": str(_build(tmp_path / "dist", "live")),
           "QLIB_STUDIO_STORAGE_DIR": str(tmp_path / "st"),
           "QLIB_STUDIO_DATABASE_URL": f"sqlite:///{tmp_path / 'x.db'}"}
    backend = Path(__file__).resolve().parents[1]
    loop = ("import subprocess,sys,time\n"
            "for _ in range(2):\n"
            f"    p=subprocess.Popen([sys.executable,'-m','uvicorn','app.main:app','--port','{port}','--host','127.0.0.1'])\n"
            f"    open({str(tmp_path / 'pid')!r},'w').write(str(p.pid)); p.wait()\n")
    sup = subprocess.Popen([sys.executable, "-c", loop], cwd=backend, env=env, start_new_session=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def fetch(after=None):
        for _ in range(200):
            try:
                pid = (tmp_path / "pid").read_text()
                if pid and pid != after:
                    req = urllib.request.Request(f"http://127.0.0.1:{port}/", headers=HTML)
                    return pid, urllib.request.urlopen(req, timeout=2).read().decode()
            except OSError:
                pass
            time.sleep(0.2)
        raise AssertionError("server did not come up")

    try:
        pid, body = fetch()
        assert "live" in body
        os.kill(int(pid), 9)
        pid2, body2 = fetch(pid)
        assert pid2 != pid and body2 == body
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/assets/app-live.js", timeout=5).read() == b"live"
    finally:
        os.killpg(sup.pid, 9)
        sup.wait()
