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
