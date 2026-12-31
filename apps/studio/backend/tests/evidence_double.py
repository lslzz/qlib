"""Test double for the paired evaluator that still returns complete, consistent daily evidence."""
from app.services.production import evaluate


def install(monkeypatch, target):
    """``target(base, cand) -> (ic_base, ic_cand)``; counts, digests and rankings stay real."""
    real = evaluate.evaluate_pair

    def double(cfg, base, cand, sessions, **kw):
        r = real(cfg, base, cand, sessions, **kw)
        want = target(base, cand)
        for i, row in enumerate(x for x in r["days"] if x["ic_valid"]):
            wobble = 0.2 if i % 2 else -0.2
            for side, ic in zip(("base", "candidate"), want):
                row[f"ic_{side}"] = row[f"rank_ic_{side}"] = ic + wobble
        for side in ("base", "candidate"):
            r[side]["ic_main_board"] = evaluate._ic_summary(r["days"], side)
        return r

    monkeypatch.setattr(evaluate, "evaluate_pair", double)


def approve(cfg, cid, **kw):
    """Approve confirming the version currently on record, as an operator reading the report would."""
    from app.services.production import candidates

    return candidates.approve(cfg, cid, acceptance=candidates.open_candidate(cfg, cid)["state"].get(
        "acceptance_version"), **kw)


def weekly_inputs(parts):
    import hashlib
    import json

    return {"parts": dict(parts), "quotes": [], "industry_days": [],
            "digest": hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()}
