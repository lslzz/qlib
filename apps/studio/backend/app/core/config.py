import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
# Parent qlib monorepo: /data/ai/qlib
QLIB_REPO_ROOT = PROJECT_ROOT.parent.parent


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _package_version() -> str:
    try:
        return version("qlib-studio")
    except PackageNotFoundError:
        return "0.3.0"


STORAGE_DIR = _project_path(os.environ.get("QLIB_STUDIO_STORAGE_DIR", "storage"))
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS_DIR = PROJECT_ROOT / "configs" / "qlib_templates"
CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

WORKFLOWS_DIR = STORAGE_DIR / "workflows"
WORKFLOWS_DIR.mkdir(exist_ok=True)

RDAGENT_LOGS_DIR = STORAGE_DIR / "logs" / "rdagent"
RDAGENT_LOGS_DIR.mkdir(parents=True, exist_ok=True)

RDAGENT_WORKING_DIR = PROJECT_ROOT
RDAGENT_OUTPUT_DIR = STORAGE_DIR / "rdagent_outputs"
RDAGENT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Keep market data on the /data volume (not the system disk home).
DEFAULT_QLIB_DATA_PATH = os.environ.get("QLIB_STUDIO_DEFAULT_DATA_PATH") or str(QLIB_REPO_ROOT / "qlib_data" / "cn_data")


def qlib_data_path() -> str:
    """The batch's pinned provider when one is set, else the entry resolved once."""
    pinned = os.environ.get("QLIB_PROVIDER_PIN")
    if pinned:
        return pinned
    return os.path.realpath(DEFAULT_QLIB_DATA_PATH)


DEFAULT_MLFLOW_DIR = Path(os.environ.get("QLIB_STUDIO_DEFAULT_MLFLOW_DIR") or QLIB_REPO_ROOT / "examples" / "mlruns")
DEFAULT_SAFE_WORKING_DIR = str(QLIB_REPO_ROOT / "examples")


class Settings(BaseSettings):
    app_name: str = "Qlib Research Terminal"
    app_version: str = _package_version()
    debug: bool = False

    database_url: str = f"sqlite:///{STORAGE_DIR / 'qlib_studio.db'}"

    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8080",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ]

    model_config = {"env_prefix": "QLIB_STUDIO_"}


settings = Settings()
