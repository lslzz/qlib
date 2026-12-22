import os
import subprocess
import sys
import tempfile

from app.services.production.scratch import pipeline_scratch, sweep_stale


def test_scratch_redirects_and_cleans(tmp_path, monkeypatch):
    monkeypatch.delenv("JOBLIB_TEMP_FOLDER", raising=False)
    before_tmpdir = os.environ.get("TMPDIR")
    with pipeline_scratch(tmp_path) as d:
        assert d.parent == tmp_path
        assert os.environ["TMPDIR"] == str(d)
        assert os.environ["JOBLIB_TEMP_FOLDER"] == str(d)
        f = tempfile.NamedTemporaryFile(delete=False)
        f.close()
        assert os.path.dirname(f.name) == str(d)
        tempfile.mkdtemp()
    assert not d.exists()
    assert os.environ.get("TMPDIR") == before_tmpdir
    assert "JOBLIB_TEMP_FOLDER" not in os.environ


def test_scratch_cleans_on_exception(tmp_path):
    try:
        with pipeline_scratch(tmp_path) as d:
            (d / "x").write_text("x")
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert not d.exists()


def test_sweep_stale_removes_dead_pid_only(tmp_path):
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    dead = tmp_path / f"run_{p.pid}_1"
    alive = tmp_path / f"run_{os.getppid()}_1"
    other = tmp_path / "keepme"
    for x in (dead, alive, other):
        x.mkdir()
    removed = sweep_stale(tmp_path)
    assert removed == [dead.name]
    assert alive.exists() and other.exists()
