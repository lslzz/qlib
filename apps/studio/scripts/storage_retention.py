#!/usr/bin/env python3
"""Storage inventory with a recoverable quarantine.

The default run only reads. Quarantining needs the reviewed plan and an approver;
permanent deletion needs another approval after the observation period.

  storage_retention.py [inventory] [--out plan.json]
  storage_retention.py quarantine --plan plan.json --approver NAME
  storage_retention.py restore --batch ID [--path PATH]
  storage_retention.py purge --batch ID --approver NAME
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import yaml

STUDIO = Path(__file__).resolve().parents[1]
DAY = 86400.0
RETENTION_DAYS = {"handler_cache": 7, "ddgda_cache": 30, "mlflow_experiment": 30, "research_run": 14, "log": 30,
                  "report_archive": 90, "scratch": 1, "board_cache": 1, "riskdata_cache": 14}
OBSERVATION_DAYS = 7
HANDLER = re.compile(r"^[A-Za-z]\w*\.[0-9a-f]{10}\.pkl$")
STAMPED = re.compile(r"(20\d{6}(\d{6}|_?\d{6}|T\d{6})?)")
EXPERIMENT = re.compile(r"^(studio_[a-z0-9_]+?|data_sim_s\d+)_(?:strict_)?(20\d{12})(_tasks)?$")
DDGDA = re.compile(r"^ddgda(_[a-z0-9]+_h\d+_s\d+_20\d{12})?$")
TOKEN = re.compile(rb"[A-Za-z0-9_][A-Za-z0-9_.\-]{3,}")
TEXT = (".json", ".yaml", ".yml")
LINES = (".jsonl",)
BINARY_REFS = re.compile(r"^(task|tasks_.*\.pkl|internal_data_.*\.pkl|.*manager.*\.pkl)$")
MAX_REF_BYTES = 256 << 20
RELEASE_FORMAT, CANDIDATE_FORMAT = "studio_release_v1", "studio_candidate_v1"
ACTIVE_LOGS = re.compile(r"^(cron_|uvicorn_|vite_|frontend|backend|alerts)")


@dataclass
class Item:
    kind: str
    path: str
    root: str
    bytes: int
    age_days: float
    fingerprint: str
    ids: list[str] = field(default_factory=list)
    retain: str | None = None
    referenced_by: str | None = None
    modified: float = 0.0

    @property
    def eligible(self) -> bool:
        return self.retain is None


class RetentionError(RuntimeError):
    pass


class Layout:
    def __init__(self, cfg: dict[str, Any], *, studio: Path, storage: Path | None = None):
        p = cfg["paths"]
        self.cfg, self.studio = cfg, studio
        self.signals, self.reports, self.state = (Path(p[k]) for k in ("signal_dir", "report_dir", "state_dir"))
        self.prod = self.signals.parent
        self.storage = storage or self.prod.parent
        self.research = Path(p.get("research_root") or self.prod / "research")
        uri = str(p.get("mlflow_uri") or "")
        self.mlflow = Path(uri.removeprefix("file://").removeprefix("file:")) if uri.startswith("file:") else None
        self.quarantine = self.storage / "quarantine"
        evo = cfg.get("evolution") or {}
        self.champion = self.state / str(evo.get("snapshot_dir") or "champion_snapshot")
        self.locks = [self.state / ".pipeline_cron.lock", self.research / ".research.lock",
                      self.signals / ".publish.lock", self.research / "rolling" / ".lock"]


def _measure(path: Path) -> tuple[int, float, str, str | None]:
    """Size, newest mtime, identity and any link problem of a tree, never following links."""
    if path.is_symlink():
        return 0, 0.0, "", "symlink"
    total, newest, problem = 0, 0.0, None
    h = hashlib.sha256()
    stack = [path]
    rows = []
    while stack:
        cur = stack.pop()
        st = cur.lstat()
        if cur.is_symlink():
            problem = "contains_symlink"
            continue
        newest = max(newest, st.st_mtime)
        if cur.is_dir():
            stack.extend(cur.iterdir())
            continue
        if st.st_nlink > 1:
            problem = problem or "hard_link"
        total += st.st_size
        rows.append((str(cur.relative_to(path.parent)), st.st_ino, st.st_size, st.st_mtime_ns))
    for r in sorted(rows):
        h.update(repr(r).encode())
    return total, newest, h.hexdigest()[:20], problem


def _allocated(paths: list[Path]) -> int:
    """Disk space held by ``paths``, counting each inode once."""
    seen: set[tuple[int, int]] = set()
    total = 0
    for path in paths:
        if path.is_symlink() or not path.exists():
            continue
        for f in [path, *(path.rglob("*") if path.is_dir() else ())]:
            try:
                st = f.lstat()
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen or f.is_symlink():
                continue
            seen.add(key)
            total += st.st_blocks * 512
    return total


def _open_files() -> set[tuple[int, int]]:
    seen: set[tuple[int, int]] = set()
    for fd in Path("/proc").glob("[0-9]*/fd/*"):
        try:
            st = fd.stat()
        except OSError:
            continue
        seen.add((st.st_dev, st.st_ino))
    return seen


def _is_open(path: Path, opened: set[tuple[int, int]]) -> bool:
    for f in [path] if path.is_file() else path.rglob("*"):
        try:
            st = f.lstat()
        except OSError:
            continue
        if (st.st_dev, st.st_ino) in opened:
            return True
    return False


def _children(d: Path) -> list[Path]:
    try:
        return sorted(d.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return []


def _family(name: str) -> str:
    return STAMPED.sub("*", name)


class Inventory:
    def __init__(self, layout: Layout, *, now: float | None = None, days: dict[str, float] | None = None):
        self.l = layout
        self.now = now if now is not None else time.time()
        conf = (layout.cfg.get("ops") or {}).get("retention") or {}
        self.days = {**RETENTION_DAYS, **conf, **(days or {})}
        self.items: list[Item] = []
        self.blockers: list[str] = []
        self.kept: list[dict[str, Any]] = []
        self.parked: list[Item] = []
        self.warnings: list[str] = []
        self.unknown: list[dict[str, str]] = []
        self.evidence: list[dict[str, Any]] = []

    # -- candidates ---------------------------------------------------------
    def _add(self, kind: str, path: Path, root: Path, ids: list[str] | None = None, retain: str | None = None
             ) -> Item:
        try:
            size, newest, fp, problem = _measure(path)
        except OSError as e:
            size, newest, fp, problem = 0, self.now, "", f"unreadable:{type(e).__name__}"
        base = root.resolve()
        if not problem and base not in path.resolve().parents:
            problem = "outside_root"
        item = Item(kind, str(path), str(root), size, round((self.now - newest) / DAY, 1), fp,
                    ids or [path.name], retain or problem, modified=newest)
        if problem:
            item.retain = problem
        if item.eligible and item.age_days < self.days[kind]:
            item.retain = f"within_{self.days[kind]:g}d_retention"
        self.items.append(item)
        return item

    def _keep_newest(self, items: list[Item], family) -> None:
        best: dict[str, Item] = {}
        for i in items:
            f = family(i)
            if f not in best or i.modified > best[f].modified:
                best[f] = i
        for i in best.values():
            if i.eligible:
                i.retain = "newest_of_family"

    def discover(self) -> None:
        l = self.l
        caches = [l.state, l.research / "cache" / "ddgda", l.research / "cache"]
        for d in caches:
            for f in _children(d):
                if HANDLER.match(f.name):
                    self._add("handler_cache", f, d)
                elif DDGDA.match(f.name):
                    self._add("ddgda_cache", f, d)
        self._keep_newest([i for i in self.items if i.kind == "ddgda_cache" and "_" in Path(i.path).name],
                          lambda i: (i.root, _family(Path(i.path).name)))

        exps: list[Item] = []
        lane = l.research / "mlruns"
        for store in (l.mlflow, lane):
            if store is None or not store.is_dir():
                continue
            for d in _children(store):
                if not d.name.isdigit():
                    continue
                meta = self._yaml(d / "meta.yaml")
                name = str((meta or {}).get("name") or "")
                if not EXPERIMENT.match(name):
                    self.unknown.append({"path": str(d), "reason": "unrecognized_experiment"})
                    continue
                runs = [r.name for r in _children(d) if r.is_dir()]
                # Experiment ids repeat across stores; the research store is keyed by name and runs.
                ids = [name, *runs] if store == lane else [name, d.name, *runs]
                exps.append(self._add("mlflow_experiment", d, store, ids))
        if not (l.mlflow and l.mlflow.is_dir()) and l.cfg["paths"].get("mlflow_uri"):
            self.blockers.append("mlflow_store_unreadable")
        self._keep_newest([i for i in exps if not i.ids[0].endswith("_tasks")],
                          lambda i: (i.root, _family(i.ids[0])))

        runs = []
        for d in _children(l.research / "runs"):
            rec = d / "run.json"
            runs.append(self._add("research_run", d, l.research / "runs",
                                  retain=None if rec.is_file() else "unfinished_research_run"))
        self._keep_newest(runs, lambda i: "research")

        logs = [self._add("log", f, l.studio / "logs") for f in _children(l.studio / "logs")
                if f.suffix == ".log" and STAMPED.search(f.name) and not ACTIVE_LOGS.match(f.name)]
        self._keep_newest(logs, lambda i: _family(Path(i.path).name))

        for base in (l.reports, l.research / "results" / "reports"):
            for sub in _children(base):
                if not sub.is_dir() or sub.is_symlink():
                    continue
                if sub.name.startswith("."):
                    self._evidence(sub, "unfinished_report")
                    self.blockers.append(f"interrupted_report_swap:{sub}")
                    continue
                summary = sub / "summary.json"
                unfinished = not summary.is_file() and any(sub.glob("nav_*.csv"))
                if summary.is_file():
                    try:
                        body = json.loads(summary.read_text(encoding="utf-8"))
                        unfinished = isinstance(body, dict) and (body.get("status") in ("running", "pending")
                                                                 or ("finished_at" in body and not body["finished_at"]))
                    except (OSError, ValueError):
                        unfinished = True
                if unfinished:
                    self._evidence(sub, "unfinished_report")
                stamped = [f for f in _children(sub) if STAMPED.search(f.name)]
                self._keep_newest([self._add("report_archive", f, sub,
                                             retain="unfinished_report" if unfinished else None) for f in stamped],
                                  lambda i: (i.root, _family(Path(i.path).name)))
        live = None
        if (l.signals / "CURRENT.json").exists():
            meta = l.signals / "releases" / str(self._json(l.signals / "CURRENT.json").get("release_id")) / "meta.json"
            live = self._json(meta).get("data_version") if meta.is_file() else None
        for d in _children(l.research / "cache" / "riskdata"):
            if d.is_dir() and not d.name.startswith("."):
                self._add("riskdata_cache", d, d.parent, [d.name],
                          retain="live_data_version" if d.name == live else None)
        self._keep_newest([i for i in self.items if i.kind == "riskdata_cache"], lambda i: "riskdata")

        qroot = Path(l.cfg["paths"].get("qlib_root") or STUDIO.parents[1]) / ".qlib" / "scratch"
        for d in _children(qroot):
            m = re.match(r"^run_(\d+)_", d.name)
            if m:
                alive = Path(f"/proc/{m.group(1)}").exists()
                self._add("scratch", d, qroot, retain="owner_alive" if alive else None)
        for f in _children(l.storage / "board_cache"):
            if f.suffix == ".json":
                self._add("board_cache", f, l.storage / "board_cache")

    def _evidence(self, path: Path, reason: str, **extra: Any) -> None:
        self.evidence.append({"path": str(path), "reason": reason, **extra})

    def _keep(self, path: Path, role: str) -> None:
        if path.exists() or path.is_symlink():
            size = _measure(path)[0]
            self.kept.append({"path": str(path), "role": role, "bytes": size})

    # -- references ---------------------------------------------------------
    def _yaml(self, f: Path) -> dict[str, Any] | None:
        try:
            v = yaml.safe_load(f.read_text(encoding="utf-8"))
            return v if isinstance(v, dict) else None
        except (OSError, ValueError, yaml.YAMLError):
            self.blockers.append(f"unreadable:{f}")
            return None

    def _json(self, f: Path, fmt: str | None = None) -> dict[str, Any]:
        try:
            v = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(v, dict) or (fmt and v.get("format") != fmt):
                raise ValueError
            return v
        except (OSError, ValueError):
            self.blockers.append(f"corrupt_or_missing:{f}")
            return {}

    def verify_manifests(self) -> None:
        l = self.l
        current = l.signals / "CURRENT.json"
        releases = l.signals / "releases"
        ids = set()
        for d in _children(releases):
            if d.name.startswith(".") or not d.is_dir():
                continue
            ids.add(d.name)
            man = self._json(d / "manifest.json", RELEASE_FORMAT)
            self._json(d / "meta.json")
            ledger = self._json(d / "ledger_dates.json")
            if man and man.get("release_id") != d.name:
                self.blockers.append(f"manifest_mismatch:{d}")
            for name, info in (man.get("files") or {}).items():
                p = d / name
                if p.is_file() and p.stat().st_size != info.get("size"):
                    self.blockers.append(f"payload_mismatch:{p}")
            if not (d / "official.pkl").exists() and man:
                ids.discard(d.name)
            for owner in set(map(str, ledger.values())):
                if not (releases / owner / "manifest.json").is_file() or not (releases / owner / "meta.json").is_file():
                    self.blockers.append(f"dangling_ledger_owner:{owner}")
                    break
        if current.exists():
            rid = self._json(current).get("release_id")
            if rid not in ids:
                self.blockers.append(f"current_release_missing:{rid}")
            pins = self._json(releases / "pins.json") if (releases / "pins.json").exists() else {}
            for role, pin in pins.items():
                if pin not in ids:
                    self.blockers.append(f"pinned_release_missing:{pin}")
                self._evidence(releases / str(pin), f"pinned_release:{role}")
            if rid in ids:
                owners = set(map(str, self._json(releases / rid / "ledger_dates.json").values()))
                self._evidence(releases / rid / "ledger_dates.json", "historical_owners", owners=len(owners),
                               metadata_only=sorted(owners - ids))
        cands = l.signals / "candidates"
        for d in _children(cands):
            if d.name.startswith(".") or not d.is_dir():
                continue
            man = self._json(d / "manifest.json", CANDIDATE_FORMAT)
            self._json(d / "meta.json")
            st = self._json(d / "state.json")
            if man and man.get("candidate_id") != d.name:
                self.blockers.append(f"manifest_mismatch:{d}")
            if st and not st.get("status"):
                self.blockers.append(f"candidate_state_unknown:{d}")
            self._candidate_evidence(d, st, releases, ids)
        if (cands / "ACTIVE.json").exists():
            cid = self._json(cands / "ACTIVE.json").get("candidate_id")
            if cid and not (cands / str(cid) / "manifest.json").is_file():
                self.blockers.append(f"active_candidate_missing:{cid}")
        champ = l.champion / "snapshot_meta.json"
        if champ.exists() and (base := self._json(champ).get("release_id")):
            if base not in ids:
                self.blockers.append(f"champion_base_missing:{base}")
            self._evidence(releases / str(base), "champion_snapshot")
        promo = l.state / "last_promotion.json"
        if promo.exists():
            last = self._json(promo)
            if last and not last.get("rollback"):
                prev = last.get("previous_release")
                if prev and prev not in ids:
                    self.blockers.append(f"rollback_base_missing:{prev}")
                self._evidence(promo, "rollback_chain", release_id=last.get("release_id"), previous_release=prev)
        snaps = l.prod / "snapshots"
        if (snaps / "CURRENT.json").exists():
            sid = self._json(snaps / "CURRENT.json").get("snapshot_id")
            man = self._json(snaps / str(sid) / "manifest.json")
            for f in man.get("files") or []:
                if not (snaps / str(sid) / str(f.get("name"))).is_file():
                    self.blockers.append(f"snapshot_file_missing:{sid}/{f.get('name')}")
            self._evidence(snaps / str(sid), "exported_snapshot", release_id=man.get("release_id"))
        for d in _children(l.research / "runs"):
            if (d / "inputs.json").is_file() and not (d / "run.json").is_file():
                inp = self._json(d / "inputs.json")
                tree = inp.get("provider_path")
                if tree and not Path(tree).exists():
                    self.warnings.append(f"research_provider_missing:{d.name}")
                self._evidence(d, "research_input", release_id=inp.get("release_id"),
                               data_version=inp.get("data_version"), provider_path=tree)
                if tree:
                    self._keep(Path(tree), f"research_provider:{d.name}")
        uri = l.cfg["paths"].get("provider_uri")
        if uri:
            entry = Path(uri)
            for _ in range(16):
                if not entry.is_symlink():
                    break
                nxt = Path(os.path.normpath(entry.parent / os.readlink(entry)))
                if nxt.parent.name.endswith(".versions"):
                    break
                entry = nxt
            for lease in _children(entry.with_name(f"{entry.name}.versions") / ".leases"):
                if _held(lease):
                    self._keep(lease.parent.parent / lease.name, "leased_provider")
        for live in (l.signals / "models", l.champion / "models"):
            if (live / "manifest.json").exists():
                self._json(live / "manifest.json")
        self._check_jobs()

    def _candidate_evidence(self, d: Path, st: dict[str, Any], releases: Path, ids: set[str]) -> None:
        status = st.get("status")
        if status in ("shadow", "awaiting_approval", "research_comparison"):
            for base in {st.get("base_release"), (st.get("long_window") or {}).get("base_release")} - {None}:
                if base not in ids:
                    self.blockers.append(f"candidate_base_missing:{d.name}:{base}")
                self._evidence(releases / str(base), f"candidate_base:{d.name}")
            want = (st.get("long_window") or {}).get("base_sha256")
            replay = d / "base_replay.pkl"
            if want and (not replay.is_file() or hashlib.sha256(replay.read_bytes()).hexdigest() != want):
                self.blockers.append(f"candidate_base_replay_mismatch:{d.name}")
        if st.get("approval_intent") or (d / "acceptance.json").is_file():
            self._evidence(d, f"candidate_decision:{status}")
        shadow = d / "shadow" / "manifest.json"
        if shadow.is_file():
            days = self._json(shadow).get("days") or {}
            for day, e in days.items():
                f = shadow.parent / "days" / str(e.get("file"))
                if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != e.get("sha256"):
                    self.blockers.append(f"shadow_mismatch:{d.name}:{day}")
                    break
            self._evidence(shadow.parent, "shadow_ledger", days=len(days))

    def _check_jobs(self) -> None:
        ops = self.l.state / "ops"
        for f in [*ops.glob("job_*.json"), *_children(ops / "stages")]:
            if f.suffix == ".json":
                rec = self._json(f)
                if rec.get("status") == "running":
                    self.blockers.append(f"unfinished_job:{rec.get('task') or rec.get('stage')}")
        queue = ops / "research_queue.json"
        if queue.exists():
            for stage in self._json(queue):
                self.warnings.append(f"queued_research:{stage}")
        db = self.l.storage / "qlib_studio.db"
        if db.is_file():
            try:
                if Path(f"{db}-wal").exists():
                    raise sqlite3.Error("pending write-ahead log")
                con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
                try:
                    rows = con.execute("select id, status, pid from jobs where status in ('running','pending')"
                                       ).fetchall()
                finally:
                    con.close()
                for jid, status, pid in rows:
                    if status == "running" and pid and not Path(f"/proc/{int(pid)}").exists():
                        self.warnings.append(f"stale_studio_job:{jid}")
                    else:
                        self.blockers.append(f"unfinished_studio_job:{jid}")
            except sqlite3.Error as e:
                self.blockers.append(f"studio_jobs_unreadable:{e}")
        for lock in self.l.locks:
            if _held(lock):
                self.blockers.append(f"lock_held:{lock.name}")

    def _sources(self) -> Iterator[Path]:
        l = self.l
        roots = [l.signals, l.reports, l.state, l.research, l.prod / "snapshots", l.storage / "audits",
                 l.storage / "workflows", l.storage / "rdagent_outputs", l.storage / "frontend",
                 *[p for p in _children(l.prod) if p.name.endswith("backups")],
                 l.studio / "configs"]
        seen: set[Path] = set()
        for r in roots:
            for dirpath, dirs, files in os.walk(r):
                dirs[:] = [d for d in dirs if d not in ("__pycache__",)]
                for name in files:
                    f = Path(dirpath) / name
                    if f in seen or HANDLER.match(name):
                        continue
                    if f.suffix in (*TEXT, *LINES) or BINARY_REFS.match(name) or ".bak" in name:
                        seen.add(f)
                        yield f
        for f in _children(l.storage):
            if f.is_file() and f.suffix in (*TEXT, *LINES):
                yield f
        for store in (l.mlflow, l.research / "mlruns"):
            if store is None or not store.is_dir():
                continue
            for exp in _children(store):
                for run in _children(exp) if exp.name.isdigit() else ():
                    task = run / "artifacts" / "task"
                    if task.is_file():
                        yield task

    def trace(self) -> None:
        index: dict[bytes, Item] = {}
        generic: dict[str, Item] = {}
        for i in self.items:
            if i.kind in ("board_cache", "scratch"):
                continue
            for t in i.ids:
                if t == "ddgda":  # a common word; only a path to that directory counts
                    generic["state/ddgda"] = i
                elif i.kind == "riskdata_cache":  # named after a data version every release mentions
                    generic[f"riskdata/{t}"] = i
                else:
                    index[t.encode()] = i
        owners = {Path(i.path): i for i in self.items if Path(i.path).is_dir()}
        graph: dict[int | None, list[tuple[Item, str]]] = {}

        def owner_of(f: Path) -> Item | None:
            for p in f.parents:
                if p in owners:
                    return owners[p]
            return None

        def scan(data: bytes, src: str, own: Item | None) -> None:
            hits = {t for t in (x.rstrip(b".") for x in set(TOKEN.findall(data))) if t in index}
            targets = [index[t] for t in hits]
            targets += [i for suffix, i in generic.items() if re.search(re.escape(suffix.encode()) + rb"(?![\w.-])", data)]
            for target in targets:
                if target is not own:
                    graph.setdefault(id(own) if own else None, []).append((target, src))

        scan(json.dumps(self.l.cfg, default=str).encode(), "pipeline_config", None)
        for f in self._sources():
            if f.is_symlink():
                self.blockers.append(f"linked_reference:{f}")
                continue
            try:
                if f.stat().st_size > MAX_REF_BYTES:
                    self.blockers.append(f"reference_too_large:{f}")
                    continue
                data = f.read_bytes()
            except OSError:
                self.blockers.append(f"unreadable:{f}")
                continue
            own = owner_of(f)
            if own is None and f.suffix in (*TEXT, *LINES):
                self._check_text(f, data)
            scan(data, str(f), own)

        for i in self.parked:
            for f in Path(i.path).rglob("*") if Path(i.path).is_dir() else ():
                if f.is_file() and (f.suffix in (*TEXT, *LINES) or BINARY_REFS.match(f.name)):
                    scan(f.read_bytes(), str(f), i)

        # An experiment and its task companion are kept or dropped together.
        by_name = {(i.root, i.ids[0]): i for i in self.items if i.kind == "mlflow_experiment"}
        for (store, name), i in by_name.items():
            mate = name.removesuffix("_tasks") if name.endswith("_tasks") else name + "_tasks"
            other = by_name.get((store, mate))
            if other is not None:
                graph.setdefault(id(i), []).append((other, f"companion:{name}"))

        # Everything reached from a kept root stays, transitively.
        queue = list(graph.get(None, []))
        for i in self.items:
            if not i.eligible:
                queue.extend(graph.get(id(i), []))
        while queue:
            target, src = queue.pop()
            if target.eligible:
                target.retain, target.referenced_by = "referenced", src
                queue.extend(graph.get(id(target), []))
            elif target.referenced_by is None and target.retain != "referenced":
                target.referenced_by = src

    def _check_text(self, f: Path, data: bytes) -> None:
        try:
            if f.suffix == ".json":
                json.loads(data)
            elif f.suffix in LINES:
                for ln in data.splitlines():
                    if ln.strip():
                        json.loads(ln)
            elif f.suffix in (".yaml", ".yml"):
                yaml.safe_load(data)
        except (ValueError, yaml.YAMLError):
            self.blockers.append(f"corrupt:{f}")

    def build(self) -> dict[str, Any]:
        l = self.l
        for path, role in ((l.signals / "models", "live_models"), (l.signals / "releases", "releases"),
                           (l.signals / "candidates", "candidates"), (l.signals / ".model_backups", "model_rollback"),
                           (l.champion, "champion_rollback"), (l.prod / "signal_backups", "rollback_backup"),
                           (l.prod / "report_backups", "rollback_backup"), (l.prod / "snapshots", "snapshots"),
                           (l.storage / "audits", "audit"), (l.state / "intraday_quotes", "intraday_evidence"), (l.research / "results", "research_results"),
                           (l.research / "rolling", "rolling_candidate"), (l.signals / "models_challenger",
                                                                            "legacy_challenger")):
            self._keep(path, role)
        self.discover()
        self.items.extend(self.parked)
        self.verify_manifests()
        opened = _open_files()
        for i in self.items:
            if i.eligible and _is_open(Path(i.path), opened):
                i.retain = "open_by_process"
        self.trace()
        blockers = sorted(set(self.blockers))
        if blockers:
            for i in self.items:
                if i.eligible:
                    i.retain = "blocked_inventory"
        rows = [{**asdict(i), "ids": i.ids[:2]} for i in self.items]
        eligible = [r for r in rows if r["retain"] is None]
        body = {"format": "studio_retention_v1", "created_at": datetime.fromtimestamp(self.now).isoformat(
            timespec="seconds"), "production": str(l.prod), "retention_days": self.days, "blockers": blockers, "warnings": self.warnings,
            "eligible_bytes": sum(r["bytes"] for r in eligible), "eligible": eligible,
            "reclaimable_bytes": _allocated([Path(r["path"]) for r in eligible]),
            "retained": [r for r in rows if r["retain"] is not None], "protected": self.kept,
            "protected_bytes": _allocated([Path(k["path"]) for k in self.kept]),
            "evidence": self.evidence, "unknown": self.unknown}
        body["plan_id"] = hashlib.sha256(json.dumps(
            [(r["path"], r["fingerprint"]) for r in eligible]).encode()).hexdigest()[:16]
        return body


def _held(path: Path) -> bool:
    if path in _MY_LOCKS:
        return False
    try:
        st = path.stat()
        lines = Path("/proc/locks").read_text().splitlines()
    except OSError:
        return False
    want = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    return any(len(p) > 5 and "->" not in p and p[5] == want for p in (ln.split() for ln in lines))


_MY_LOCKS: set[Path] = set()


@contextmanager
def _exclusive(layout: Layout) -> Iterator[None]:
    with ExitStack() as stack:
        for lock in layout.locks[:3]:
            lock.parent.mkdir(parents=True, exist_ok=True)
            fh = stack.enter_context(lock.open("a+"))
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RetentionError(f"{lock.name} is held; try again when the pipeline is idle") from None
            _MY_LOCKS.add(lock)
            stack.callback(_MY_LOCKS.discard, lock)
        yield


def _write(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def inventory(layout: Layout, **kw) -> dict[str, Any]:
    return Inventory(layout, **kw).build()


def quarantine(layout: Layout, plan: dict[str, Any], *, approver: str, now: float | None = None) -> dict[str, Any]:
    """Move reviewed items aside after proving again that nothing needs them."""
    if not approver.strip():
        raise RetentionError("an approver is required")
    if plan.get("format") != "studio_retention_v1" or plan.get("production") != str(layout.prod):
        raise RetentionError("plan belongs to another storage root")
    now = now if now is not None else time.time()
    with _exclusive(layout):
        inv = Inventory(layout, now=now, days=plan.get("retention_days"))
        fresh = inv.build()
        ids = {i.path: i.ids for i in inv.items}
        if fresh["blockers"]:
            raise RetentionError(f"inventory blocked: {fresh['blockers'][:5]}")
        still = {r["path"]: r for r in fresh["eligible"]}
        batch = f"{datetime.fromtimestamp(now):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        bdir = layout.quarantine / batch
        (bdir / "items").mkdir(parents=True)
        rec: dict[str, Any] = {"batch": batch, "approver": approver, "plan_id": plan.get("plan_id"),
                               "created_at": now, "moved": [], "skipped": []}
        _write(bdir / "batch.json", rec)
        for n, r in enumerate(plan.get("eligible") or []):
            cur = still.get(r["path"])
            if cur is None or cur["fingerprint"] != r["fingerprint"]:
                rec["skipped"].append({"path": r["path"], "reason": "changed_or_referenced_since_plan"})
                continue
            src = Path(r["path"])
            dst = bdir / "items" / f"{n:05d}-{src.name}"
            if src.parent.stat().st_dev != layout.quarantine.stat().st_dev:
                rec["skipped"].append({"path": r["path"], "reason": "other_filesystem"})
                continue
            entry = {"from": str(src), "to": str(dst), "kind": r["kind"], "bytes": r["bytes"],
                     "ids": ids[r["path"]]}
            rec["moved"].append(entry)
            _write(bdir / "batch.json", rec)
            os.rename(src, dst)
        _write(bdir / "batch.json", rec)
        return rec


def _batch(layout: Layout, batch: str) -> tuple[Path, dict[str, Any]]:
    if Path(batch).name != batch or batch.startswith("."):
        raise RetentionError("invalid batch id")
    d = layout.quarantine / batch
    try:
        return d, json.loads((d / "batch.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise RetentionError(f"unknown batch {batch}") from None


def restore(layout: Layout, batch: str, *, path: str | None = None) -> dict[str, Any]:
    with _exclusive(layout):
        d, rec = _batch(layout, batch)
        out: dict[str, list[str]] = {"restored": [], "conflicts": [], "missing": []}
        for e in rec["moved"]:
            if (path and e["from"] != path) or e.get("restored"):
                continue
            src, dst = Path(e["to"]), Path(e["from"])
            if not src.exists():
                out["missing"].append(e["from"])
            elif dst.exists() or dst.is_symlink():
                out["conflicts"].append(e["from"])
            else:
                os.rename(src, dst)
                e["restored"] = True
                out["restored"].append(e["from"])
            _write(d / "batch.json", rec)
        return out


def purge(layout: Layout, batch: str, *, approver: str, now: float | None = None) -> dict[str, Any]:
    if not approver.strip():
        raise RetentionError("an approver is required")
    with _exclusive(layout):
        d, rec = _batch(layout, batch)
        age = ((now if now is not None else time.time()) - rec["created_at"]) / DAY
        if age < OBSERVATION_DAYS:
            raise RetentionError(f"batch is under observation for {OBSERVATION_DAYS} days ({age:.1f} so far)")
        inv = Inventory(layout)
        inv.parked = [Item(e["kind"], e["to"], str(d), e["bytes"], 0.0, "", e["ids"]) for e in rec["moved"]
                      if not e.get("restored") and Path(e["to"]).exists()]
        fresh = inv.build()
        if fresh["blockers"]:
            raise RetentionError(f"inventory blocked: {fresh['blockers'][:5]}")
        needed = [i.path for i in inv.parked if not i.eligible]
        if needed:
            raise RetentionError(f"quarantined items are referenced again: {needed[:5]}")
        freed = 0
        for e in rec["moved"]:
            p = Path(e["to"])
            if e.get("restored") or not p.exists():
                continue
            if p.parent != d / "items":
                raise RetentionError(f"unexpected quarantine path {p}")
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
            freed += e["bytes"]
        rec.update(purged_by=approver, purged_at=now or time.time(), freed_bytes=freed)
        _write(d / "batch.json", rec)
        return {"batch": batch, "freed_bytes": freed}


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return str(n)


def _summary(plan: dict[str, Any]) -> str:
    lines = [f"plan {plan['plan_id']}: {len(plan['eligible'])} items, {_size(plan['eligible_bytes'])}"]
    lines += [f"BLOCKED {b}" for b in plan["blockers"]]
    lines += [f"WARNING {w}" for w in plan.get("warnings", [])]
    lines.append(f"protected {len(plan.get('protected', []))} roots, {_size(plan.get('protected_bytes', 0))}; "
                 f"evidence {len(plan.get('evidence', []))}; unknown {len(plan.get('unknown', []))}")
    lines += [f"  {i['kind']:<18} {_size(i['bytes']):>9} {i['age_days']:>6}d {i['ids'][0]}  {i['path']}"
              for i in plan["eligible"] if i["kind"] != "board_cache"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.environ.get("QLIB_STUDIO_PIPELINE_CONFIG")
                    or str(STUDIO / "configs/production/pipeline.yaml"))
    ap.add_argument("--studio", default=str(STUDIO))
    sub = ap.add_subparsers(dest="cmd")
    inv = sub.add_parser("inventory")
    inv.add_argument("--out")
    q = sub.add_parser("quarantine")
    q.add_argument("--plan", required=True)
    q.add_argument("--approver", required=True)
    r = sub.add_parser("restore")
    r.add_argument("--batch", required=True)
    r.add_argument("--path")
    p = sub.add_parser("purge")
    p.add_argument("--batch", required=True)
    p.add_argument("--approver", required=True)
    a = ap.parse_args(argv)
    conf = Path(a.config)
    layout = Layout(yaml.safe_load(conf.read_text(encoding="utf-8")), studio=Path(a.studio))
    try:
        if a.cmd in (None, "inventory"):
            plan = inventory(layout)
            if getattr(a, "out", None):
                _write(Path(a.out), plan)
            print(_summary(plan))
            return 0
        if a.cmd == "quarantine":
            out = quarantine(layout, json.loads(Path(a.plan).read_text()), approver=a.approver)
        elif a.cmd == "restore":
            out = restore(layout, a.batch, path=a.path)
        else:
            out = purge(layout, a.batch, approver=a.approver)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    except RetentionError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
