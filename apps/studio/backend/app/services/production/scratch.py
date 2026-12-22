"""Per-run scratch dir on disk for pipeline temp files.

/tmp and /dev/shm are tmpfs here, so leaked temp files consume RAM. qlib's
``Recorder.load_object`` never removes the mlflow download copy for local
storage, and joblib memmaps outlive killed workers.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DEFAULT_ROOT = Path(os.environ.get("QLIB_ROOT", "/data/ai/qlib")) / ".qlib" / "scratch"
_PREFIX = "run_"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_stale(root: Path) -> list[str]:
    """Remove run dirs whose owning pid has exited."""
    removed: list[str] = []
    if not root.is_dir():
        return removed
    for d in root.iterdir():
        if not d.is_dir() or not d.name.startswith(_PREFIX):
            continue
        try:
            pid = int(d.name[len(_PREFIX):].split("_", 1)[0])
        except ValueError:
            continue
        if pid != os.getpid() and not _pid_alive(pid):
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
    return removed


@contextmanager
def pipeline_scratch(root: Path | str | None = None) -> Iterator[Path]:
    root = Path(root or os.environ.get("QLIB_SCRATCH_ROOT") or DEFAULT_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    sweep_stale(root)
    run_dir = root / f"{_PREFIX}{os.getpid()}_{int(time.time())}"
    run_dir.mkdir()
    keys = ("TMPDIR", "JOBLIB_TEMP_FOLDER")
    saved_env = {k: os.environ.get(k) for k in keys}
    saved_tempdir = tempfile.tempdir
    for k in keys:
        os.environ[k] = str(run_dir)
    tempfile.tempdir = str(run_dir)
    try:
        yield run_dir
    finally:
        tempfile.tempdir = saved_tempdir
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(run_dir, ignore_errors=True)
