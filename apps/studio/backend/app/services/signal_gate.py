"""冲突收敛：Qlib 为主，量价共振为确认/否决；冲突 → HOLD。"""

from __future__ import annotations

from typing import Any


def resolve_action(
    *,
    qlib_bias: str,  # up / down / flat / missing
    ensemble_side: str,  # bull / bear / flat
    ensemble_strong: bool,
    missing_pred: bool,
    limit_like: bool = False,
    name: str = "",
) -> dict[str, Any]:
    """返回 stance ∈ BUY/SELL/HOLD + gate + reason。"""
    if missing_pred:
        return {
            "stance": "HOLD",
            "gate": "missing_pred",
            "detail": "不在当前 Qlib 预测池，仅行情观察",
            "primary": "qlib",
        }
    if "ST" in (name or "").upper():
        return {
            "stance": "HOLD",
            "gate": "constraint",
            "detail": "ST 约束，不做操作建议",
            "primary": "qlib",
        }
    if limit_like:
        return {
            "stance": "HOLD",
            "gate": "constraint",
            "detail": "接近涨跌停/极端波动，只跟踪不追",
            "primary": "qlib",
        }

    # Qlib 主方向
    if qlib_bias == "up":
        if ensemble_side == "bear" and ensemble_strong:
            return {
                "stance": "HOLD",
                "gate": "conflict",
                "detail": "Qlib 偏多但量价强空共振，冲突观望",
                "primary": "qlib",
            }
        return {
            "stance": "BUY",
            "gate": "ok" if ensemble_side != "bear" else "soft",
            "detail": (
                "Qlib 相对偏强"
                + ("，量价共振确认" if ensemble_side == "bull" else "，量价未强确认")
            ),
            "primary": "qlib",
        }
    if qlib_bias == "down":
        if ensemble_side == "bull" and ensemble_strong:
            return {
                "stance": "HOLD",
                "gate": "conflict",
                "detail": "Qlib 偏弱但量价强多共振，冲突观望",
                "primary": "qlib",
            }
        return {
            "stance": "SELL",
            "gate": "ok" if ensemble_side != "bull" else "soft",
            "detail": (
                "Qlib 相对偏弱"
                + ("，量价共振确认" if ensemble_side == "bear" else "，量价未强确认")
            ),
            "primary": "qlib",
        }

    return {
        "stance": "HOLD",
        "gate": "neutral",
        "detail": "Qlib 截面中性，观望为主",
        "primary": "qlib",
    }


DIAGNOSIS_LABELS = {"BUY": "诊断偏强", "SELL": "诊断偏弱", "HOLD": "诊断中性"}


def diagnosis_label(gate: dict[str, Any]) -> str:
    """Per-stock diagnosis wording; it is never an account order."""
    if gate.get("gate") in ("missing_pred", "constraint"):
        return "仅观察"
    return DIAGNOSIS_LABELS.get(str(gate.get("stance")), "诊断未知")


INTENT_LABELS = {
    "no_context": "无账户上下文", "unavailable": "计划不可用", "order": "计划换仓", "hold": "继续持有",
    "skipped": "未纳入计划", "untradable": "当前不可交易", "no_change": "不换仓", "out_of_pool": "不在策略池",
    "no_signal": "缺信号",
}
_UNTRADABLE_SKIPS = ("LIMIT_UP_SKIP", "NO_EXECUTABLE_PRICE", "ST_FILTER")


def intent(status: str, reason: str, **fields: Any) -> dict[str, Any]:
    return {"status": status, "label": INTENT_LABELS[status], "reason": reason, "action": None,
            "order_shares": 0, "held_shares": 0, "price": None, "executable": False, **fields}


def intent_from_plan(inst: str, plan: dict[str, Any], *, in_pool: bool, has_score: bool) -> dict[str, Any]:
    """Copy one instrument's action out of a ``build_rebalance_plan`` result."""
    order = next((o for o in (*plan.get("sells", []), *plan.get("buys", [])) if o.get("instrument") == inst), None)
    hold = next((h for h in plan.get("holds", []) if h.get("instrument") == inst), None)
    skip = next((s for s in plan.get("skipped_candidates", []) if s.get("instrument") == inst), None)
    if order:
        blocked = (plan.get("binding") or {}).get("blocked")
        return intent("order", order.get("reason") or "", action=order["action"], order_shares=order["order_shares"],
                      held_shares=int(order.get("current_shares") or 0), price=order.get("price"),
                      executable=bool(order.get("executable")) and not blocked, target_shares=order.get("target_shares"),
                      blocked=order.get("price_code") or (None if order.get("executable") else "no_quote") or blocked,
                      blocked_note=order.get("price_note"))
    if hold:
        blocked = hold.get("exit_blocked") or hold.get("limit_status") == "LIMIT_DOWN_LOCKED"
        return intent("untradable" if blocked else "hold", hold.get("note") or "", held_shares=int(hold["shares"]),
                      price=hold.get("price"), executable=bool(hold.get("executable")))
    if skip:
        status = "untradable" if skip.get("tag") in _UNTRADABLE_SKIPS else "skipped"
        return intent(status, skip.get("reason") or "", tag=skip.get("tag"))
    if not in_pool:
        if has_score:
            return intent("out_of_pool", "该股票不在执行台的策略候选池")
        return intent("no_signal", "当前信号版本没有该股票的分数")
    return intent("no_change", "本轮执行台计划没有涉及该股票")
