import os
import re
import signal
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import PROJECT_ROOT, RDAGENT_LOGS_DIR, RDAGENT_OUTPUT_DIR
from app.db.database import SessionLocal
from app.db.models import Job
from app.services.secret_sanitizer import sanitize_command_args, sanitize_text

VALID_SCENARIOS = {"fin_factor", "fin_model", "fin_quant", "fin_factor_report"}

SCENARIO_DESCRIPTIONS = {
    "fin_factor": "Iterative Factor Evolution",
    "fin_model": "Iterative Model Evolution",
    "fin_quant": "Joint Factor & Model Evolution",
    "fin_factor_report": "Factor Extraction from Reports",
}

_SAFE_WORKING_DIRS = {
    PROJECT_ROOT.resolve(),
    (PROJECT_ROOT / "backend").resolve(),
}

_configured = os.environ.get("QLIB_STUDIO_SAFE_WORKING_DIR")
if _configured:
    _SAFE_WORKING_DIRS.add(Path(_configured).expanduser().resolve())

_DANGEROUS_ENV_KEYS = {
    "PATH",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "PYTHONPATH",
    "PYTHONHOME",
    "SHELL",
    "BASH_ENV",
    "ENV",
    "CDPATH",
    "IFS",
    "PROMPT_COMMAND",
    "HOME",
    "USER",
    "LOGNAME",
    "TMPDIR",
    "TEMP",
    "TMP",
}

_SHELL_META_PATTERN = re.compile(r"[;&|`$(){}!<>\\]")


def _is_process_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _resolve_working_dir(working_dir: str) -> Path:
    """Resolve and validate working directory against an allow-list."""
    raw = working_dir.strip() or "."
    if ".." in Path(raw).parts:
        raise ValueError("Working directory path traversal is not allowed")

    if raw == ".":
        resolved = PROJECT_ROOT.resolve()
    else:
        candidate = Path(raw).expanduser()
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            resolved = (PROJECT_ROOT / candidate).resolve()

    if not resolved.is_dir():
        raise ValueError(f"Working directory does not exist: {working_dir}")

    if resolved not in _SAFE_WORKING_DIRS:
        raise ValueError(
            "Working directory must be '.', project root, backend, or QLIB_STUDIO_SAFE_WORKING_DIR"
        )

    return resolved


def _validate_extra_args(args: list[str]) -> list[str]:
    """Validate extra args — block shell metacharacters and empty strings."""
    validated: list[str] = []
    for arg in args:
        stripped = arg.strip()
        if not stripped:
            continue
        if _SHELL_META_PATTERN.search(stripped):
            raise ValueError(
                f"Argument contains disallowed characters: {stripped!r}. "
                "Shell metacharacters (;&|`$(){} etc.) are not permitted."
            )
        validated.append(stripped)
    return validated


def _validate_env_vars(env_vars: dict[str, str]) -> dict[str, str]:
    """Validate env var keys — block dangerous overrides and key injection."""
    validated: dict[str, str] = {}
    for key, value in env_vars.items():
        clean_key = key.strip()
        if not clean_key:
            continue
        if "=" in clean_key or "\n" in clean_key or "\0" in clean_key:
            raise ValueError(f"Invalid environment variable name: {clean_key!r}")
        if clean_key.upper() in _DANGEROUS_ENV_KEYS:
            raise ValueError(f"Environment variable {clean_key!r} is not allowed to be overridden.")
        if "\0" in value or "\n" in value:
            raise ValueError(
                f"Environment variable {clean_key!r} value contains disallowed characters."
            )
        validated[clean_key] = value
    return validated


def _load_dotenv_file(env_path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env without exposing values to callers/logs."""
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    try:
        text = env_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return loaded
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key or key.upper() in _DANGEROUS_ENV_KEYS:
            continue
        loaded[key] = value
    return loaded


def _build_env(env_vars: dict[str, str], *, working_dir: Path | None = None) -> dict[str, str]:
    """Merge dotenv + user env on top of the current process environment.

    Never logs or returns the merged dict — caller must not print it.
    """
    merged = os.environ.copy()
    # Prefer Studio venv so subprocess finds `rdagent`.
    venv_bin = Path(sys.executable).resolve().parent
    conda_shim = PROJECT_ROOT / "scripts" / "bin"
    # venv must come before conda shim so `python` resolves to the real interpreter.
    path_parts = [str(venv_bin), str(conda_shim), merged.get("PATH", "")]
    merged["PATH"] = os.pathsep.join(p for p in path_parts if p)
    merged.setdefault("QLIB_VENV_BIN", str(venv_bin))
    # RD-Agent FactorCoSTEER uses CondaConf(CONDA_DEFAULT_ENV); point at our shim/venv.
    merged.setdefault("CONDA_DEFAULT_ENV", "studio")
    # Factor code is executed via bare `python_bin` (default "python"); force venv interpreter.
    merged.setdefault("FACTOR_CoSTEER_python_bin", str(venv_bin / "python"))
    if working_dir is not None:
        dotenv = _load_dotenv_file(working_dir / ".env")
        merged.update(dotenv)
    merged.update(env_vars)
    # LiteLLM openai/* embeddings read OPENAI_API_BASE / OPENAI_BASE_URL, not
    # EMBEDDING_OPENAI_*. Chat uses deepseek/* + DEEPSEEK_API_KEY, so it is safe
    # to point OpenAI client vars at the local embedding server.
    emb_base = (merged.get("EMBEDDING_OPENAI_BASE_URL") or "").strip()
    emb_key = (merged.get("EMBEDDING_OPENAI_API_KEY") or "").strip()
    if emb_base:
        merged["OPENAI_API_BASE"] = emb_base
        merged["OPENAI_BASE_URL"] = emb_base
        if emb_key:
            merged["OPENAI_API_KEY"] = emb_key
    return merged


def _monitor_job(job_id: int, process: subprocess.Popen, log_file):
    """Background thread: wait for process exit, update DB status."""
    try:
        process.wait()
    finally:
        log_file.close()

    db = SessionLocal()
    try:
        job = db.query(Job).filter(Job.id == job_id).first()
        if not job:
            return
        if job.status == "cancelled":
            return

        job.exit_code = process.returncode
        job.finished_at = datetime.now()

        if process.returncode == 0:
            job.status = "success"
        else:
            job.status = "failed"

        db.commit()
    finally:
        db.close()


def _resolve_rdagent_bin() -> str:
    """Resolve rdagent executable: honor explicit PATH first, else fall back to Studio venv."""
    import shutil

    from_path = shutil.which("rdagent")
    if from_path:
        return from_path
    # Do not resolve() sys.executable: uv venv python may point at a shared CPython
    # directory that does not contain console scripts like `rdagent`.
    candidates = [
        Path(sys.prefix) / "bin" / "rdagent",
        Path(sys.executable).parent / "rdagent",
    ]
    return next((str(p) for p in candidates if p.is_file()), "rdagent")


def start_rdagent_job(
    db: Session,
    scenario: str,
    working_dir: str = ".",
    extra_args: list[str] | None = None,
    env_vars: dict[str, str] | None = None,
) -> Job:
    """Create a job record and launch rdagent in a subprocess.

    Returns the Job immediately (status will be 'running' or 'failed').
    """
    if scenario not in VALID_SCENARIOS:
        raise ValueError(
            f"Invalid scenario: {scenario}. Must be one of: {', '.join(sorted(VALID_SCENARIOS))}"
        )

    run_dir = _resolve_working_dir(working_dir)

    safe_args = _validate_extra_args(extra_args or [])
    # Short-loop defaults for fin_factor to limit token burn when UI omits args.
    if scenario == "fin_factor":
        joined = " ".join(safe_args)
        if "--loop-n" not in joined:
            safe_args.extend(["--loop-n", "1"])
        if "--step-n" not in joined:
            safe_args.extend(["--step-n", "1"])
    safe_env = _validate_env_vars(env_vars or {})

    rdagent_bin = _resolve_rdagent_bin()
    cmd: list[str] = [rdagent_bin, scenario]
    cmd.extend(safe_args)

    job = Job(
        name=f"rdagent: {scenario}",
        type="rdagent",
        scenario=scenario,
        workflow_path="",
        working_dir=str(run_dir),
        status="pending",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    log_path = RDAGENT_LOGS_DIR / f"{job.id}.log"
    job.log_path = str(log_path)
    db.commit()

    log_file = open(log_path, "w")

    # Log only a redacted command. The subprocess still receives the real argv.
    safe_cmd_for_log = sanitize_command_args(cmd)
    log_file.write(f"[rdagent] scenario: {scenario}\n")
    log_file.write(f"[rdagent] working_dir: {run_dir}\n")
    log_file.write(f"[rdagent] command: {' '.join(safe_cmd_for_log)}\n")
    if safe_env:
        log_file.write(f"[rdagent] extra env vars: {', '.join(sorted(safe_env.keys()))}\n")
    log_file.write("-" * 60 + "\n")
    log_file.flush()

    try:
        RDAGENT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        process_env = _build_env(safe_env, working_dir=run_dir)
        # Keep RD-Agent artifacts under Studio storage when supported by env.
        process_env.setdefault("RD_AGENT_SETTINGS_CACHE", str(RDAGENT_OUTPUT_DIR / ".cache"))

        process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd=str(run_dir),
            env=process_env,
            start_new_session=True,
        )

        job.pid = process.pid
        job.status = "running"
        job.started_at = datetime.now()
        db.commit()

        monitor_thread = threading.Thread(
            target=_monitor_job,
            args=(job.id, process, log_file),
            daemon=True,
        )
        monitor_thread.start()

    except FileNotFoundError:
        job.status = "failed"
        job.finished_at = datetime.now()
        job.exit_code = -1
        log_file.write(
            "Error: 'rdagent' command not found.\n"
            "Make sure RD-Agent is installed: pip install rdagent\n"
        )
        log_file.close()
        db.commit()
    except Exception as exc:
        job.status = "failed"
        job.finished_at = datetime.now()
        job.exit_code = -1
        log_file.write(f"Error starting process: {exc}\n")
        log_file.close()
        db.commit()

    return job


def list_rdagent_jobs(db: Session) -> list[Job]:
    """List all RD-Agent jobs, newest first."""
    return db.query(Job).filter(Job.type == "rdagent").order_by(Job.created_at.desc()).all()


def get_rdagent_job(db: Session, job_id: int) -> Job:
    """Get a single RD-Agent job by ID."""
    job = db.query(Job).filter(Job.id == job_id, Job.type == "rdagent").first()
    if not job:
        raise ValueError(f"RD-Agent job not found: {job_id}")
    return job


def get_rdagent_job_logs(job_id: int) -> str:
    """Read the log file for a job."""
    log_path = RDAGENT_LOGS_DIR / f"{job_id}.log"
    if not log_path.exists():
        return ""
    return sanitize_text(log_path.read_text())


def cancel_rdagent_job(db: Session, job_id: int) -> Job:
    """Cancel a running job by sending SIGTERM to its process group."""
    job = db.query(Job).filter(Job.id == job_id, Job.type == "rdagent").first()
    if not job:
        raise ValueError(f"RD-Agent job not found: {job_id}")

    if job.status != "running":
        raise ValueError(f"Job is not running: {job.status}")

    job.status = "cancelled"
    job.finished_at = datetime.now()
    job.exit_code = -signal.SIGTERM
    db.commit()

    if job.pid and _is_process_running(job.pid):
        try:
            os.killpg(os.getpgid(job.pid), signal.SIGTERM)
        except OSError:
            pass

    log_path = RDAGENT_LOGS_DIR / f"{job_id}.log"
    if log_path.exists():
        with open(log_path, "a") as f:
            f.write("\n[Job cancelled by user: process group terminated]\n")

    return job
