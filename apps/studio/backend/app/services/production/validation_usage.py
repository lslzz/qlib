"""Project-wide record of which periods were already looked at.

Independence depends on the research project, the target, the investment scope
and the trading sessions, never on how an experiment is described.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import uuid
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any

PROTOCOL = "validation_usage_v1"
MODES = ("independent", "joint", "exploratory")
CORRECTIONS = ("bonferroni", "holm")
ANCHOR = ".validation_anchor.json"
# Periods inspected before this ledger existed; they can never be independent evidence.
KNOWN_HISTORY = [{"window": ["2025-01-02", "2026-12-30"], "horizon": 5,
                  "source": "b9 and acceptance review 2026-12-30: 2025-2026 already inspected"}]


def _err(msg: str) -> Exception:
    from app.services.production.experiments import ExperimentError

    return ExperimentError(msg)


def _bad(msg: str) -> Exception:
    return _err(f"usage ledger unavailable: {msg}")


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _is_live(cfg: dict[str, Any]) -> bool:
    from app.services.production import admission

    return admission.required(cfg)


def _home(cfg: dict[str, Any]) -> Path:
    """Where the anchor lives. Formal configurations share the installation's own."""
    if _is_live(cfg):
        from app.core.config import PROJECT_ROOT

        return (Path(PROJECT_ROOT) / "storage").resolve()
    return Path(cfg["paths"]["signal_dir"]).resolve().parent.parent


def anchor(cfg: dict[str, Any]) -> Path:
    given = cfg["paths"].get("validation_anchor")
    return Path(given) if given else _home(cfg) / ANCHOR


def default_root(cfg: dict[str, Any]) -> Path:
    return _home(cfg) / ".validation_ledger"


def target_of(cfg: dict[str, Any]) -> str:
    expr = "".join(str((cfg.get("label") or {}).get("expression") or "").split())
    if not expr:
        raise _err("validation needs a label expression")
    return "t-" + hashlib.sha256(expr.encode()).hexdigest()[:16]


def scope_of(cfg: dict[str, Any]) -> str:
    from app.services.production.universe import ExecutionScope

    s = ExecutionScope.from_cfg(cfg)
    if not s.verified:
        raise _err(f"investment scope unknown: {s.reason}")
    return s.scope_id


def _calendar(cfg: dict[str, Any]) -> list[str]:
    from app.services.production.time_contract import provider_calendar

    return provider_calendar(cfg["paths"]["provider_uri"])


def _horizon(cfg: dict[str, Any]) -> int:
    from app.services.production.evaluation_contract import label_horizon

    return int(label_horizon(cfg))


def _window(w: Any) -> list[str] | None:
    try:
        a, b = (date.fromisoformat(x).isoformat() for x in w)
    except (TypeError, ValueError):
        return None
    return [a, b] if a <= b else None


def span(cal: list[str], window: list[str], horizon: int) -> dict[str, Any]:
    import pandas as pd

    i, j = bisect_left(cal, window[0]), bisect_right(cal, window[1]) - 1
    n = max(0, j - i + 1)
    last = cal[j] if n else window[1]
    k = (j if n else i - 1) + horizon
    mature = n > 0 and k < len(cal) and window[1] <= cal[-1]
    if 0 <= k < len(cal) and window[1] <= cal[-1]:
        settle = cal[k]
    else:
        # Beyond the known calendar, allow generously for holidays.
        settle = str((pd.Timestamp(max(last, window[1])) + pd.offsets.BDay(2 * horizon + 10)).date())
    return {"window": list(window), "sessions": [cal[i], cal[j]] if n else None, "n_sessions": n,
            "horizon": horizon, "settle_through": settle, "mature": mature}


def overlap(cal: list[str], a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any] | None:
    def count(lo: str, hi: str) -> int:
        return max(0, bisect_right(cal, hi) - bisect_left(cal, lo)) if lo <= hi else 0

    (a0, a1), (b0, b1) = a["window"], b["window"]
    lo, hi = max(a0, b0), min(a["settle_through"], b["settle_through"])
    if lo > hi:
        return None
    days, wide = count(lo, min(a1, b1)), count(lo, hi)
    # Dates outside the calendar cannot be counted; treat the intersection as real.
    if not wide and cal[0] <= lo and hi <= cal[-1]:
        return None
    na, nb = count(a0, a1), count(b0, b1)
    return {"days": days, "share_of_this": round(days / na, 4) if na else None,
            "share_of_prior": round(days / nb, 4) if nb else None, "label_span_days": wide,
            "label_span": [lo, hi]}


# -- storage ------------------------------------------------------------------

def _write(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _locked(cfg: dict[str, Any]):
    a = anchor(cfg)
    try:
        a.parent.mkdir(parents=True, exist_ok=True)
        fh = a.with_name(ANCHOR + ".lock").open("a+")
    except OSError as e:
        raise _bad(str(e)) from None
    with fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class Book:
    def __init__(self, cfg: dict[str, Any], head: dict[str, Any], rows: list[dict[str, Any]]):
        self.cfg, self.head, self.rows = cfg, head, rows
        self.root = Path(head["root"])
        self.log = self.root / "usage" / "log.jsonl"
        self.project, self.ledger_id = head["project"], head["ledger_id"]

    def add(self, type_: str, **kw) -> dict[str, Any]:
        row = json.loads(json.dumps({"seq": len(self.rows), "type": type_, "at": _now(), "pid": os.getpid(),
                                     "prev": self.rows[-1]["sha256"] if self.rows else self.ledger_id, **kw},
                                    default=str))
        row["sha256"] = _sha(row)
        try:
            with self.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.rows.append(row)
            self.seal()
        except OSError as e:
            raise _bad(str(e)) from None
        return row

    def seal(self) -> None:
        self.head = {**self.head, "count": len(self.rows), "head": self.rows[-1]["sha256"]}
        _write(anchor(self.cfg), self.head)

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [r for r in self.rows if r["type"] == kind]

    def uses(self) -> list[dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for r in self.rows:
            if r["type"] == "use":
                u = {k: v for k, v in r.items() if k not in ("type", "prev", "sha256")}
                u.update(events=[{"state": "started", "at": r["at"], "attempt_id": r["use_id"],
                                  "operator": r["operator"]}], state="started", views=1, result=None,
                         attempt_id=r["use_id"])
                if r["kind"] in ("legacy", "screen"):
                    u["state"] = "viewed"
                out[r["use_id"]] = u
            elif r["type"] == "event":
                u = out[r["use_id"]]
                e = {k: v for k, v in r.items() if k not in ("type", "prev", "sha256", "seq", "use_id")}
                u["events"].append(e)
                u.update(state=r["state"], attempt_id=r["attempt_id"])
                u["views"] += r["state"] == "recovered"
                if r["state"] == "done":
                    u["result"] = r["result"]
        return list(out.values())

    def find(self, **kw) -> dict[str, Any] | None:
        return next((u for u in self.uses() if all(u.get(k) == v for k, v in kw.items())), None)


def _load(cfg: dict[str, Any], root: Path) -> Book:
    a = anchor(cfg)
    if not a.is_file():
        raise _bad("not initialized or anchor missing")
    try:
        head = json.loads(a.read_text(encoding="utf-8"))
        if head["protocol"] != PROTOCOL:
            raise _bad("unknown protocol")
        if Path(head["root"]) != Path(root).resolve():
            raise _bad(f"switched from {head['root']} to {root}")
        raw = (Path(head["root"]) / "usage" / "log.jsonl").read_text(encoding="utf-8")
        if not raw.endswith("\n"):
            raise _bad("torn log")
        rows, prev = [], head["ledger_id"]
        for n, line in enumerate(raw.splitlines()):
            r = json.loads(line)
            if r["seq"] != n or r["prev"] != prev or r["sha256"] != _sha(
                    {k: v for k, v in r.items() if k != "sha256"}):
                raise _bad(f"chain broken at {n}")
            prev = r["sha256"]
            rows.append(r)
        n = head["count"]
        # One extra chained row is a crash between the append and the anchor update.
        if not n <= len(rows) <= n + 1 or rows[n - 1]["sha256"] != head["head"]:
            raise _bad("log does not match its anchor")
        if rows[0]["type"] != "init" or rows[0]["project"] != head["project"]:
            raise _bad("project mismatch")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        from app.services.production.experiments import ExperimentError

        if isinstance(e, ExperimentError):
            raise
        raise _bad(f"{type(e).__name__}: {e}") from None
    book = Book(cfg, head, rows)
    if len(rows) > n:
        book.seal()
    return book


@contextmanager
def opened(cfg: dict[str, Any], root: Path, ledger_id: str | None = None):
    """Exclusive access for the whole project."""
    with _locked(cfg):
        book = _load(cfg, root)
        if ledger_id is not None and ledger_id != book.ledger_id:
            raise _bad("experiment was registered against another ledger")
        _check_migrated(book)
        yield book


def _old_uses(root: Path) -> list[tuple[Path, dict[str, Any] | None]]:
    """Per-registration ledgers that were opened."""
    from app.services.production import experiments as ex

    out = []
    for f in sorted(root.glob("*/events.jsonl")):
        try:
            ev = ex._events(f.parent)
            if not any(e.get("state") == "started" for e in ev):
                continue
        except (ex.ExperimentError, AttributeError, OSError):
            out.append((f.parent, None))
            continue
        try:
            out.append((f.parent, ex._read_json(f.parent / "selection.json")))
        except ex.ExperimentError:
            out.append((f.parent, None))
    return out


def _check_migrated(book: Book) -> None:
    known = {r.get("local") for r in book.of("use")}
    lost = [d.name for d, _ in _old_uses(book.root) if d.name not in known]
    if lost:
        raise _bad(f"unmigrated validation use in {','.join(lost[:3])}")


def _named(by: str) -> str:
    if not (by or "").strip():
        raise _err("a named operator is required")
    return by.strip()


def _legacy(cal: list[str], item: Any, project: str, by: str) -> dict[str, Any]:
    item = item if isinstance(item, dict) else {}
    w, h = _window(item.get("window")), item.get("horizon")
    if not w or not str(item.get("source") or "").strip() or type(h) is not int or h < 0:
        raise _err("history entries need window, source and horizon")
    return {"use_id": uuid.uuid4().hex, "kind": "legacy", "project": project, "target": "*", "scope": "*",
            **span(cal, w, h), "source": str(item["source"]), "local": item.get("local"),
            "data_version": item.get("data_version"), "candidates": item.get("candidates") or [],
            "operator": by, "independent": False}


def init(cfg: dict[str, Any], root: Path, *, project: str, by: str, history: list[dict[str, Any]] | None,
         legacy_workspaces: list[Path] = ()) -> dict[str, Any]:
    from app.services.production import experiments as ex

    by = _named(by)
    if not (project or "").strip():
        raise _err("a stable project name is required")
    if not isinstance(history, list):
        raise _err("history of already viewed periods must be declared, even when empty")
    cal = _calendar(cfg)
    rows = [_legacy(cal, h, project, by) for h in history]
    if _is_live(cfg):
        for k in KNOWN_HISTORY:
            if not any(r["window"][0] <= k["window"][0] and r["window"][1] >= k["window"][1]
                       and r["horizon"] >= k["horizon"] for r in rows):
                raise _err(f"history migration incomplete: {k['window']} ({k['source']})")
    root = Path(root).resolve()
    with _locked(cfg):
        if anchor(cfg).exists() or (root / "usage").exists():
            raise _bad("already initialized")
        for d, sel in _old_uses(root):
            try:
                item = {"window": sel["validation_window"], "source": str(d), "local": d.name,
                        "horizon": _horizon({"label": sel["label"]}), "data_version": sel.get("data_version"),
                        "candidates": [sel.get("arm")]}
                rows.append(_legacy(cal, item, project, by))
            except Exception as e:
                raise _err(f"history migration incomplete for {d.name}: {e}") from None
        for f in sorted((root / "registered").glob("*.json")):
            try:
                seal = ex._read_json(f)
                rows.append(_legacy(cal, {"window": seal["screen_window"], "source": str(f),
                                          "horizon": seal["horizon"]}, project, by))
            except Exception as e:
                raise _err(f"history migration incomplete for registration {f.stem}: {e}") from None
        for ws in map(Path, legacy_workspaces):
            try:
                reg = ex._read_json(ws / "registration.json")
                h = _horizon({"label": reg["label"]})
                wins = [reg["screen_window"]] + ([reg["validation_window"]] if ex._legacy_used(ws) else [])
                rows += [_legacy(cal, {"window": w, "source": str(ws), "horizon": h,
                                       "data_version": reg.get("data_version")}, project, by) for w in wins]
            except Exception as e:
                raise _err(f"history migration incomplete for {ws}: {e}") from None
        (root / "usage").mkdir(parents=True)
        book = Book(cfg, {"protocol": PROTOCOL, "ledger_id": uuid.uuid4().hex, "project": project.strip(),
                          "root": str(root)}, [])
        book.add("init", project=book.project, operator=by, migrated=len(rows))
        for r in rows:
            book.add("use", **r)
        return {"ledger_id": book.ledger_id, "project": book.project, "migrated": len(rows)}


# -- decisions ----------------------------------------------------------------

def _rule(book: Book, a: dict[str, Any], b: dict[str, Any]) -> str | None:
    if "*" in (b["target"], b["scope"]):
        return None
    for r in book.of("isolation"):
        k = r["dimension"]
        if a[k] != b[k] and {a[k], b[k]} == set(r["pair"]):
            return r["rule_id"]
    return None


def conflicts(book: Book, cal: list[str], me: dict[str, Any], *, joint: str | None = None
              ) -> tuple[list[dict[str, Any]], list[str]]:
    hits, isolated = [], []
    prior = book.uses() + [{**r, "use_id": f"joint:{r['design']['id']}", "kind": "joint_reservation",
                            "joint_id": r["design"]["id"]} for r in book.of("joint")]
    for u in prior:
        if joint and u.get("joint_id") == joint:
            continue
        if not u.get("mature"):
            u = {**u, **span(cal, u["window"], u["horizon"])}
        o = overlap(cal, me, u)
        if o is None:
            continue
        rule = _rule(book, me, u)
        if rule:
            isolated.append(rule)
            continue
        hits.append({"use_id": u["use_id"], "kind": u["kind"], "window": u["window"],
                     "same_target": u["target"] in ("*", me["target"]),
                     "same_scope": u["scope"] in ("*", me["scope"]), **o})
    return hits, sorted(set(isolated))


def _subject(cfg: dict[str, Any], cal: list[str], window: Any) -> dict[str, Any]:
    w = _window(window)
    if not w:
        raise _err(f"invalid window {window!r}")
    return {"target": target_of(cfg), "scope": scope_of(cfg), **span(cal, w, _horizon(cfg))}


def _refuse(hits: list[dict[str, Any]]) -> Exception:
    h = hits[0]
    return _err(f"period already viewed ({h['kind']} {h['use_id']}, {h['days']} sessions, "
                f"{h['label_span_days']} with label span); only exploratory use is allowed")


def check_design(design: Any) -> dict[str, Any]:
    d = design if isinstance(design, dict) else {}
    arms = d.get("arms")
    if not str(d.get("id") or "").strip() or not isinstance(arms, list) or len(set(arms)) < 2 \
            or len(set(arms)) != len(arms) or d.get("correction") not in CORRECTIONS:
        raise _err(f"joint design needs an id, two or more distinct arms and a correction in {CORRECTIONS}")
    return {"id": d["id"], "arms": sorted(arms), "correction": d["correction"]}


def check_mode(reg: dict[str, Any]) -> str:
    mode = reg.get("validation_mode", "independent")
    if mode not in MODES:
        raise _err(f"validation_mode must be one of {MODES}")
    if mode == "joint":
        check_design(reg.get("joint_design"))
    elif reg.get("joint_design") is not None:
        raise _err("joint_design is only valid in joint mode")
    return mode


def register_joint(book: Book, cfg: dict[str, Any], design: dict[str, Any], window: list[str], by: str) -> dict:
    d, by, cal = check_design(design), _named(by), _calendar(cfg)
    if any(r["design"]["id"] == d["id"] for r in book.of("joint")):
        raise _err(f"joint design {d['id']} already registered")
    me = _subject(cfg, cal, window)
    hits, _ = conflicts(book, cal, me)
    if hits:
        raise _refuse(hits)
    return book.add("joint", design=d, operator=by, **me)


def register_isolation(book: Book, dimension: str, a: dict[str, Any], b: dict[str, Any], basis: str,
                       by: str) -> dict:
    if dimension not in ("target", "scope"):
        raise _err("isolation dimension must be target or scope")
    if not (basis or "").strip():
        raise _err("isolation needs a documented basis")
    by = _named(by)
    f = target_of if dimension == "target" else scope_of
    pair = sorted({f(a), f(b)})
    if len(pair) != 2:
        raise _err(f"isolation needs two different values of {dimension}")
    if any(u[dimension] in pair for u in book.uses() if u["kind"] not in ("screen", "legacy")):
        raise _err("isolation cannot be registered after either side was already viewed")
    return book.add("isolation", rule_id=uuid.uuid4().hex[:12], dimension=dimension, pair=pair,
                    basis=basis.strip(), operator=by)


def _joint(book: Book, reg: dict[str, Any], me: dict[str, Any]) -> dict[str, Any]:
    d = check_design(reg.get("joint_design"))
    r = next((r for r in book.of("joint") if r["design"]["id"] == d["id"]), None)
    if r is None:
        raise _err(f"joint design {d['id']} was not registered beforehand")
    if r["design"] != d or any(r[k] != me[k] for k in ("window", "target", "scope")):
        raise _err(f"joint design {d['id']} differs from its registration")
    return d


def note_screen(book: Book, conf: dict[str, Any], stored: dict[str, Any]) -> None:
    if book.find(kind="screen", experiment_id=stored["experiment_id"]):
        return
    book.add("use", use_id=uuid.uuid4().hex, kind="screen", project=book.project,
             **_subject(conf, _calendar(conf), stored["screen_window"]),
             experiment_id=stored["experiment_id"], data_version=stored.get("data_version"),
             operator=stored.get("authorized_by"), independent=False)


def bind(book: Book, conf: dict[str, Any], stored: dict[str, Any], arm: str) -> None:
    if check_mode(stored) != "joint":
        return
    d = _joint(book, stored, _subject(conf, _calendar(conf), stored["validation_window"]))
    if arm not in d["arms"]:
        raise _err(f"arm {arm} is not part of joint design {d['id']}")
    if any(r["joint_id"] == d["id"] and r["arm"] == arm for r in book.of("bind")):
        raise _err(f"joint arm {arm} is already bound")
    book.add("bind", joint_id=d["id"], arm=arm, experiment_id=stored["experiment_id"])


def claim(book: Book, conf: dict[str, Any], stored: dict[str, Any], sel: dict[str, Any], *, aid: str,
          local: str, candidates: list[str]) -> dict[str, Any]:
    """Record the use before anything is read; returns the evidence classification."""
    mode, cal = check_mode(stored), _calendar(conf)
    me = _subject(conf, cal, sel["validation_window"])
    if not me["n_sessions"]:
        raise _err("validation window has no trading sessions")
    if not me["mature"]:
        raise _err(f"validation labels are not mature through {me['window'][1]}")
    gap = sum(sel["screen_window"][1] < x < sel["validation_window"][0] for x in cal)
    if gap < me["horizon"]:
        raise _err(f"purge gap {gap} < label horizon {me['horizon']}")
    joint = None
    if mode == "joint":
        d = _joint(book, stored, me)
        bound = {r["arm"]: r["experiment_id"] for r in book.of("bind") if r["joint_id"] == d["id"]}
        if sorted(bound) != d["arms"] or bound.get(sel["arm"]) != stored["experiment_id"]:
            raise _err(f"every arm of joint design {d['id']} must be bound before the first look")
        if any(u.get("joint_id") == d["id"] and u.get("arm") == sel["arm"] for u in book.uses()):
            raise _err(f"joint arm {sel['arm']} already viewed")
        joint = {**d, "n_arms": len(d["arms"])}
    hits, isolated = conflicts(book, cal, me, joint=joint and joint["id"])
    if hits and mode != "exploratory":
        raise _refuse(hits)
    ev = {"protocol": PROTOCOL, "ledger_id": book.ledger_id, "project": book.project, "use_id": aid,
          "mode": mode, "independent": mode != "exploratory", "already_viewed": bool(hits),
          "overlaps": hits, "isolated_by": isolated, "joint": joint}
    book.add("use", use_id=aid, kind=mode, project=book.project, **me, local=local,
             experiment_id=stored["experiment_id"], arm=sel["arm"], candidates=candidates,
             candidate_sha256=sel["candidate_sha256"], baseline_sha256=sel["baseline_sha256"],
             selection=sel["digest"], data_version=sel["data_version"], operator=sel["selected_by"],
             joint_id=joint and joint["id"], independent=ev["independent"], evidence=ev)
    return ev


def recover(book: Book, use: dict[str, Any], sel: dict[str, Any], aid: str, by: str, why: str) -> dict[str, Any]:
    if use["selection"] != sel["digest"]:
        raise _err("recovery must keep the original identity")
    if use["state"] == "done":
        raise _err("validation window already used (done)")
    if sum(e["state"] == "recovered" for e in use["events"]) >= sel["max_recoveries"]:
        raise _err("validation window already used; no recovery allowance left")
    if use["state"] in ("started", "recovered"):
        book.add("event", use_id=use["use_id"], state="interrupted", attempt_id=use["attempt_id"],
                 operator=by, note="settled_on_recovery")
    book.add("event", use_id=use["use_id"], state="recovered", attempt_id=aid, operator=by, reason=why)
    return use["evidence"]


def evidence(book: Book, attempt_id: str) -> dict[str, Any]:
    u = next((u for u in book.uses() if attempt_id and attempt_id in (u["use_id"], u["attempt_id"])), None)
    if u is None:
        raise _err(f"validation evidence {attempt_id} is unknown and not independent")
    if not u.get("independent"):
        raise _err(f"validation evidence {attempt_id} is {u['kind']} and not independent")
    if u["state"] != "done":
        raise _err(f"validation evidence {attempt_id} is {u['state']}")
    f = book.root / u["local"] / "result.json"
    try:
        ok = hashlib.sha256(f.read_bytes()).hexdigest() == u["result"]["sha256"]
    except OSError:
        ok = False
    if not ok:
        raise _err(f"validation evidence {attempt_id} was altered")
    if u["result"].get("sufficient") is not True:
        raise _err(f"validation evidence {attempt_id} is insufficient")
    return {**u["evidence"], "attempt_id": u["attempt_id"], "promotion_eligible": True,
            "target": u["target"], "scope": u["scope"], "sessions": u["sessions"], "result": u["result"]}
