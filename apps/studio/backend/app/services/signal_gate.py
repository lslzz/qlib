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
            "detail": "不在当前 Qlib 预测池（多为 CSI300），仅行情观察",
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
