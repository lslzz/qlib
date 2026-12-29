import os
import shutil
import tempfile
from pathlib import Path

import yaml

TEST_STORAGE_DIR = Path(tempfile.mkdtemp(prefix="qlib_studio_tests_"))
os.environ["QLIB_STUDIO_STORAGE_DIR"] = str(TEST_STORAGE_DIR)
os.environ["QLIB_STUDIO_DATABASE_URL"] = (
    f"sqlite:///{TEST_STORAGE_DIR / 'qlib_studio_tests.sqlite'}"
)
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{TEST_STORAGE_DIR / 'mlflow.sqlite'}"

_PROD_PIPELINE = Path(__file__).resolve().parents[2] / "configs" / "production" / "pipeline.yaml"
_SANDBOX_ROOT = TEST_STORAGE_DIR / "production"


def _write_sandbox_pipeline() -> Path:
    raw = yaml.safe_load(_PROD_PIPELINE.read_text(encoding="utf-8")) or {}
    paths = raw.setdefault("paths", {})
    paths.update(
        {
            "qlib_root": str(_SANDBOX_ROOT),
            "provider_uri": str(_SANDBOX_ROOT / "provider_missing"),
            "mlflow_uri": f"file:{_SANDBOX_ROOT / 'mlruns'}",
            "signal_dir": str(_SANDBOX_ROOT / "signals"),
            "report_dir": str(_SANDBOX_ROOT / "reports"),
            "state_dir": str(_SANDBOX_ROOT / "state"),
            "factor_candidates": str(_SANDBOX_ROOT / "factor_candidates.yaml"),
        }
    )
    portfolio = (raw.get("capabilities") or {}).get("portfolio")
    if portfolio is not None:
        portfolio["riskdata_root"] = str(_SANDBOX_ROOT / "state" / "riskdata")
    _SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
    out = _SANDBOX_ROOT / "pipeline.yaml"
    out.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out


os.environ["QLIB_STUDIO_PIPELINE_CONFIG"] = str(_write_sandbox_pipeline())


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(TEST_STORAGE_DIR, ignore_errors=True)
