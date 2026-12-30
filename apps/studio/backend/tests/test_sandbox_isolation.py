import os
from pathlib import Path

from app.core.config import PROJECT_ROOT, STORAGE_DIR
from app.services.production.config import DEFAULT_CONFIG, load_pipeline_config

PROD_STORAGE = (PROJECT_ROOT / "storage").resolve()
PROD_QLIB = Path("/data/ai/qlib/qlib_data").resolve()


def _inside(path: str | Path, root: Path) -> bool:
    p = Path(str(path).removeprefix("file:")).resolve()
    return p == root or root in p.parents


def test_default_pipeline_config_is_sandboxed():
    assert DEFAULT_CONFIG != PROJECT_ROOT / "configs" / "production" / "pipeline.yaml"
    cfg = load_pipeline_config()
    for key in ("signal_dir", "report_dir", "state_dir", "provider_uri", "mlflow_uri", "qlib_root"):
        value = cfg["paths"][key]
        assert not _inside(value, PROD_STORAGE), (key, value)
        assert not _inside(value, PROD_QLIB), (key, value)
        assert _inside(value, STORAGE_DIR.resolve()), (key, value)


def test_storage_dir_is_not_production():
    assert not _inside(STORAGE_DIR, PROD_STORAGE)


def test_artifacts_and_cache_fallbacks_stay_in_storage(monkeypatch):
    from app.main import _REPORT_DIR
    from app.services import event_risk, fundamental_risk, industry_service

    assert _inside(_REPORT_DIR, STORAGE_DIR.resolve())
    for mod, fn in ((event_risk, "_cache_file"), (fundamental_risk, "_cache_file"),
                    (industry_service, "industry_cache_path")):
        monkeypatch.setattr(mod, "load_pipeline_config", lambda: {})
        assert _inside(getattr(mod, fn)(), STORAGE_DIR.resolve())


def _strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)
    elif isinstance(obj, str):
        yield obj


def test_no_config_path_reaches_production():
    from app.core.config import DEFAULT_MLFLOW_DIR, DEFAULT_QLIB_DATA_PATH

    for v in [*_strings(load_pipeline_config()), DEFAULT_QLIB_DATA_PATH, str(DEFAULT_MLFLOW_DIR)]:
        raw = v.removeprefix("file:")
        if raw.startswith("/"):
            assert _inside(raw, STORAGE_DIR.resolve()), v


def test_outbound_network_is_blocked():
    import socket

    import pytest

    with socket.socket() as s, pytest.raises(ConnectionRefusedError, match="sandbox"):
        s.connect(("203.0.113.1", 80))


def test_scratch_minute_data_and_mlflow_stay_in_sandbox():
    from qlib.config import C

    from app.services.production import nested_day, scratch

    root = STORAGE_DIR.resolve()
    assert _inside(scratch.DEFAULT_ROOT, root)
    assert _inside(C.__dict__["_default_config"]["exp_manager"]["kwargs"]["uri"], root)
    assert nested_day._hf_provider(load_pipeline_config()) is None
    assert nested_day._hf_provider({}) is None


def test_child_process_resolves_the_same_sandbox():
    import json
    import subprocess
    import sys

    code = ("import json; from app.core.config import STORAGE_DIR, settings; "
            "from app.services.production.config import load_pipeline_config; "
            "print(json.dumps([str(STORAGE_DIR), settings.database_url, *load_pipeline_config()['paths'].values()]))")
    backend = PROJECT_ROOT / "backend"
    out = json.loads(subprocess.run([sys.executable, "-c", code], cwd=backend, check=True, capture_output=True,
                                    text=True).stdout)
    for v in out:
        assert _inside(v.removeprefix("sqlite:///"), STORAGE_DIR.resolve()), v


def test_cleanup_refuses_foreign_paths(tmp_path):
    import pytest
    from conftest import cleanup_sandbox

    with pytest.raises(PermissionError):
        cleanup_sandbox(tmp_path)


def test_child_and_production_ports_are_unreachable():
    import socket
    import subprocess
    import sys

    import pytest

    with socket.socket() as s, pytest.raises(ConnectionRefusedError, match="sandbox"):
        s.connect_ex(("127.0.0.1", 8000))
    code = "import socket; socket.socket().connect(('203.0.113.1', 80))"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert "test sandbox blocks" in r.stderr


def test_shell_and_api_entries_resolve_to_sandbox():
    import json
    import subprocess
    import sys

    from fastapi.testclient import TestClient

    from app.main import app

    r = subprocess.run(["bash", str(PROJECT_ROOT / "scripts" / "alert.sh"), "sandbox", "probe", "--dry-run"],
                       env={**os.environ, "QLIB_PYTHON": sys.executable}, capture_output=True, text=True)
    assert json.loads(r.stdout) and (Path(load_pipeline_config()["paths"]["state_dir"]) / "ops").exists()
    body = TestClient(app).get("/api/production/status")
    assert body.status_code == 200 and "/data/ai/qlib/" not in body.text
