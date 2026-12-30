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
    caps = raw.get("capabilities") or {}
    for section, key, name in (("portfolio", "riskdata_root", "state/riskdata"),
                               ("rdagent", "output_dir", "rdagent_outputs"),
                               ("nested", "provider_1min", "provider_1min_missing")):
        if isinstance(caps.get(section), dict) and key in caps[section]:
            caps[section][key] = str(_SANDBOX_ROOT / name)
    # Admission is exercised with contracts calibrated on each test's synthetic provider.
    raw["data"] = {"contract": str(_SANDBOX_ROOT / "no_contract.json"), "require_admission": False}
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
for _k in ("QLIB_JOB_RUN_ID", "QLIB_JOB_LANE", "QLIB_STUDIO_FRONTEND_DIST", "QLIB_STUDIO_SAFE_WORKING_DIR",
           "QLIB_PROVIDER_PIN", "QLIB_PROVIDER_VERSION", "QLIB_PROVIDER_ENTRY", "QLIB_TARGET_SESSION",
           "QLIB_UPDATE_NOW", "QLIB_PATCH_CN_DATA", "QLIB_SCRATCH_ROOT", "CN_DATA", "QLIB_DATA_ROOT",
           "QLIB_UPDATE_WORKDIR", "QLIB_UPDATE_STATE", "QLIB_UPDATE_LOG", "LOCK_FILE", "QLIB_OPS_STATE_DIR",
           "JOB_NAME", "JOB_LANE"):
    os.environ.pop(_k, None)
os.environ["QLIB_ROOT"] = str(_SANDBOX_ROOT)
os.environ["QLIB_MLFLOW_URI"] = f"file:{_SANDBOX_ROOT / 'mlruns'}"
os.environ["QLIB_STUDIO_API_BASE"] = "http://127.0.0.1:9"

# Only sockets bound inside the test process (or ephemeral test servers) are reachable;
# the ports of the live Studio, lslzz, MySQL and Redis services stay closed.
_GUARD = """
import socket

_BLOCKED = {8000, 8001, 3306, 6379, 5173, 5178}
_LOOP = ("127.0.0.1", "::1", "localhost")


def _check(sock, address):
    if sock.family not in (socket.AF_INET, socket.AF_INET6):
        return
    if address[0] not in _LOOP or address[1] in _BLOCKED:
        raise ConnectionRefusedError(f"test sandbox blocks outbound connection to {address!r}")


def _wrap(real):
    def guarded(self, address):
        _check(self, address)
        return real(self, address)
    return guarded


socket.socket.connect = _wrap(socket.socket.connect)
socket.socket.connect_ex = _wrap(socket.socket.connect_ex)
"""
(TEST_STORAGE_DIR / "sitecustomize.py").write_text(_GUARD, encoding="utf-8")
exec(compile(_GUARD, "sitecustomize.py", "exec"), {})
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(TEST_STORAGE_DIR), os.environ.get("PYTHONPATH"))))


def pytest_configure(config):
    from qlib.config import C

    C.__dict__["_default_config"]["exp_manager"]["kwargs"]["uri"] = os.environ["QLIB_MLFLOW_URI"]


def cleanup_sandbox(path: Path) -> None:
    if path != TEST_STORAGE_DIR or not path.name.startswith("qlib_studio_tests_"):
        raise PermissionError(f"refusing to clean outside the test sandbox: {path}")
    shutil.rmtree(path, ignore_errors=True)


def pytest_sessionfinish(session, exitstatus):
    cleanup_sandbox(TEST_STORAGE_DIR)
