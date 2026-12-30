"""Content-addressed provider versions.

A sealed provider lives in ``<entry>.versions/<data_version>`` next to its
manifest ``<data_version>.manifest.json``. The single public entry is a symlink
swapped atomically, so a reader that resolved the entry keeps one immutable
tree for the whole batch.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
from datetime import datetime
from pathlib import Path
from typing import Any

PIN_ENV = "QLIB_PROVIDER_PIN"
VERSION_ENV = "QLIB_PROVIDER_VERSION"
ENTRY_ENV = "QLIB_PROVIDER_ENTRY"
FORMAT = "studio_provider_v1"
_MEMO: dict[str, tuple[str, str]] = {}
_LEASES: list[Any] = []


def versions_dir(entry: str | Path) -> Path:
    e = Path(entry)
    return e.with_name(f"{e.name}.versions")


def manifest_path(tree: str | Path) -> Path:
    t = Path(tree)
    return t.with_name(f"{t.name}.manifest.json")


def resolve_entry(uri: str | Path) -> Path:
    """The public entry: follow alias links up to the one pointing into a versions dir."""
    p = Path(os.path.abspath(os.path.expanduser(str(uri))))
    for _ in range(16):
        if not p.is_symlink():
            return p
        target = Path(os.path.normpath(os.path.join(p.parent, os.readlink(p))))
        if target.parent.name.endswith(".versions"):
            return p
        p = target
    raise RuntimeError(f"too many provider links at {uri}")


def _walk(root: str) -> list[tuple[str, os.stat_result]]:
    out: list[tuple[str, os.stat_result]] = []
    stack = [""]
    while stack:
        rel = stack.pop()
        with os.scandir(os.path.join(root, rel)) as it:
            for e in it:
                r = f"{rel}/{e.name}" if rel else e.name
                st = e.stat(follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode):
                    raise ValueError(f"provider contains a link: {r}")
                if stat.S_ISDIR(st.st_mode):
                    stack.append(r)
                elif stat.S_ISREG(st.st_mode):
                    out.append((r, st))
    out.sort(key=lambda x: x[0])
    return out


def _file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb", buffering=0) as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _tree_digest(files: list[tuple[str, int, str]]) -> str:
    h = hashlib.sha256()
    for rel, size, sha in files:
        h.update(f"{rel}\0{size}\0{sha}\n".encode())
    return "dv1-" + h.hexdigest()[:32]


def build_manifest(root: str | Path, *, source: dict[str, Any] | None = None,
                   parent: str | None = None, reuse: dict[str, Any] | None = None) -> dict[str, Any]:
    root = str(Path(root).resolve())
    known = {f[0]: f for f in (reuse or {}).get("files") or []}
    files: list[tuple[str, int, str]] = []
    for rel, st in _walk(root):
        k = known.get(rel)
        sha = k[2] if k is not None and k[1] == st.st_size else _file_sha(os.path.join(root, rel))
        files.append((rel, st.st_size, sha))
    cal = Path(root, "calendars", "day.txt")
    days = cal.read_text(encoding="utf-8").split() if cal.is_file() else []
    return {"format": FORMAT, "data_version": _tree_digest(files), "n_files": len(files),
            "bytes": sum(f[1] for f in files),
            "calendar": {"start": days[0] if days else None, "end": days[-1] if days else None, "n": len(days)},
            "instruments": {f[0]: f[2] for f in files if f[0].startswith("instruments/")},
            "source": source or {}, "parent": parent,
            "sealed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "files": [list(f) for f in files]}


def read_manifest(tree: str | Path) -> dict[str, Any] | None:
    p = manifest_path(tree)
    if Path(tree).parent.name.endswith(".versions") and p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def verify(tree: str | Path) -> bool:
    m = read_manifest(tree)
    return bool(m) and build_manifest(tree)["data_version"] == m["data_version"] == Path(tree).name


def summary(tree: str | Path) -> dict[str, Any] | None:
    m = read_manifest(tree)
    return {k: v for k, v in m.items() if k != "files"} if m else None


def _fingerprint(files: list[tuple[str, os.stat_result]]) -> str:
    h = hashlib.sha256()
    for rel, st in files:
        h.update(f"{rel}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}\n".encode())
    return h.hexdigest()


def content_version(uri: str | Path, cache_dir: str | Path | None = None) -> str | None:
    tree = Path(uri).resolve()
    if not (tree / "calendars" / "day.txt").is_file():
        return None
    if tree.parent.name.endswith(".versions") and manifest_path(tree).is_file():
        head = tree.with_name(f"{tree.name}.id")
        return head.read_text(encoding="utf-8").strip() if head.is_file() else read_manifest(tree)["data_version"]
    files = _walk(str(tree))
    fp = _fingerprint(files)
    hit = _MEMO.get(str(tree))
    if hit and hit[0] == fp:
        return hit[1]
    cache = Path(cache_dir) / "ops" / "provider_digest.json" if cache_dir else None
    version = None
    if cache is not None and cache.is_file():
        try:
            c = json.loads(cache.read_text(encoding="utf-8"))
            version = c.get("data_version") if c.get("fingerprint") == fp else None
        except ValueError:
            pass
    if version is None:
        version = _tree_digest([(r, st.st_size, _file_sha(os.path.join(tree, r))) for r, st in files])
        if cache is not None:
            _atomic(cache, json.dumps({"fingerprint": fp, "data_version": version}))
    _MEMO[str(tree)] = (fp, version)
    return version


def _atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def seal(staged: Path, entry: Path, manifest: dict[str, Any]) -> Path:
    """Move ``staged`` into its content-addressed home; an identical sealed tree is reused."""
    vd = versions_dir(entry)
    vd.mkdir(parents=True, exist_ok=True)
    tree = vd / manifest["data_version"]
    if tree.exists():
        if read_manifest(tree) is None:
            raise RuntimeError(f"unsealed tree already at {tree}")
        return tree
    _atomic(manifest_path(tree), json.dumps(manifest, ensure_ascii=False))
    _atomic(tree.with_name(f"{tree.name}.id"), manifest["data_version"])
    os.replace(staged, tree)
    return tree


def lease_path(tree: Path) -> Path:
    return tree.parent / ".leases" / tree.name


def pin(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fix this process (and its children) on the provider version live right now."""
    uri = (cfg.get("paths") or {}).get("provider_uri")
    if not uri or not Path(uri).exists():
        return {"pinned": False, "reason": "provider_missing"}
    if os.environ.get(PIN_ENV):
        return {"pinned": True, "path": os.environ[PIN_ENV], "data_version": os.environ.get(VERSION_ENV)}
    entry = resolve_entry(uri)
    tree = Path(uri).resolve()
    version = content_version(tree, (cfg.get("paths") or {}).get("state_dir"))
    if tree.parent.name.endswith(".versions"):
        lp = lease_path(tree)
        lp.parent.mkdir(parents=True, exist_ok=True)
        fh = lp.open("a+")
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        _LEASES.append(fh)
        if Path(uri).resolve() != tree:
            # Swapped between resolve and lease: the swap finished first, so pin the survivor
            # only if the tree is still there.
            if not tree.exists():
                fh.close()
                return pin(cfg)
    os.environ.update({PIN_ENV: str(tree), VERSION_ENV: version or "", ENTRY_ENV: str(entry)})
    cfg["paths"]["provider_uri"] = str(tree)
    return {"pinned": True, "path": str(tree), "data_version": version,
            "immutable": tree.parent.name.endswith(".versions")}


def unpin() -> None:
    for k in (PIN_ENV, VERSION_ENV, ENTRY_ENV):
        os.environ.pop(k, None)
    while _LEASES:
        _LEASES.pop().close()


def apply_pin(cfg: dict[str, Any]) -> dict[str, Any]:
    pinned = os.environ.get(PIN_ENV)
    uri = (cfg.get("paths") or {}).get("provider_uri")
    if pinned and uri and str(uri) != pinned and str(resolve_entry(uri)) == os.environ.get(ENTRY_ENV):
        cfg["paths"]["provider_uri"] = pinned
    return cfg


def check_pin(cfg: dict[str, Any]) -> None:
    """Fail a batch whose provider no longer matches the version it started from."""
    expected = os.environ.get(VERSION_ENV)
    pinned = os.environ.get(PIN_ENV)
    if not pinned or not expected:
        return
    uri = Path(cfg["paths"]["provider_uri"]).resolve()
    if str(uri) != pinned:
        raise RuntimeError(f"provider path {uri} differs from pinned {pinned}")
    now = content_version(uri)
    if now != expected:
        raise RuntimeError(f"provider content changed during the batch: {expected} -> {now}")


def leased(tree: Path) -> bool:
    lp = tree.parent / ".leases" / tree.name
    if not lp.exists():
        return False
    with lp.open("a+") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return False
