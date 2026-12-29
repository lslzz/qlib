import os
import shutil
import socket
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
    caps = raw.get("capabilities") or {}
    for section, key, name in (("portfolio", "riskdata_root", "state/riskdata"),
                               ("rdagent", "output_dir", "rdagent_outputs"),
                               ("nested", "provider_1min", "provider_1min_missing")):
        if isinstance(caps.get(section), dict) and key in caps[section]:
            caps[section][key] = str(_SANDBOX_ROOT / name)
    _SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
    out = _SANDBOX_ROOT / "pipeline.yaml"
    out.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out


os.environ["QLIB_STUDIO_PIPELINE_CONFIG"] = str(_write_sandbox_pipeline())
os.environ["QLIB_STUDIO_DEFAULT_DATA_PATH"] = str(_SANDBOX_ROOT / "provider_missing")
os.environ["QLIB_STUDIO_DEFAULT_MLFLOW_DIR"] = str(_SANDBOX_ROOT / "mlruns")
for _k in ("QLIB_DATA_ALERT_WEBHOOK_URL", "QLIB_OPS_ALERT_WEBHOOK_URL", "QLIB_REBALANCE_WEBHOOK_URL", "MLFLOW_TRACKING_USERNAME",
           "MLFLOW_TRACKING_PASSWORD", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY",
           "all_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
os.environ["QLIB_NO_PREWARM"] = "1"

_real_connect = socket.socket.connect


def _sandbox_connect(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in ("127.0.0.1", "::1", "localhost"):
        raise ConnectionRefusedError(f"test sandbox blocks outbound connection to {address!r}")
    return _real_connect(self, address)


socket.socket.connect = _sandbox_connect


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(TEST_STORAGE_DIR, ignore_errors=True)
