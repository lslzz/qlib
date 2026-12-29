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
