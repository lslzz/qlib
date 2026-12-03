"""交易约束：账户权限 / ST / 涨跌停 / 极端波动 → 文案与是否限制操作。"""

from __future__ import annotations

from typing import Any

from app.services.leader_service import _board_label, _is_main_board


def evaluate_constraints(
    *,
    name: str = "",
    instrument: str = "",
    change: float | None = None,
    vol_ratio: float | None = None,
) -> dict[str, Any]:
    flags: list[str] = []
    restricted = False
    board = _board_label(instrument) if instrument else ""
    if instrument and board in {"创业板", "科创板", "北交所"}:
        flags.append(f"{board}账户权限不足，不可下单")
        restricted = True
    elif instrument and board == "ETF":
        # ETF 可观察，但不作为「可买龙头」；自选里允许分析，不因权限硬禁
        pass
    elif instrument and board not in {"主板", "ETF", "其他", ""}:
        flags.append(f"{board}不在可买范围")
        restricted = True
    if instrument and board == "其他" and not _is_main_board(instrument):
        # 非主板股票（已覆盖创业/科创）；其它异常代码
        if not str(instrument).upper().startswith(("SH51", "SH56", "SH58", "SZ15", "SZ16", "SZ18")):
            raw = instrument
            if not _is_main_board(raw):
                pass
    if "ST" in (name or "").upper():
        flags.append("ST/*ST 风险标的")
        restricted = True
    if change is not None and abs(change) >= 0.095:
        flags.append("接近涨跌停，流动性差")
        restricted = True
    elif change is not None and abs(change) >= 0.07:
        flags.append("当日波动偏大")
    if vol_ratio is not None and vol_ratio >= 3.5:
        flags.append("异常放量")
    if not flags:
        return {
            "restricted": False,
            "level": "ok",
            "flags": [],
            "banner": None,
            "detail": "无硬约束",
            "board": board or "主板",
            "tradeable": _is_main_board(instrument) if instrument else True,
        }
    level = "block" if restricted else "warn"
    banner = "；".join(flags) + (" —— 仅跟踪，不可开仓" if restricted else " —— 谨慎")
    return {
        "restricted": restricted,
        "level": level,
        "flags": flags,
        "banner": banner,
        "detail": banner,
        "board": board or "—",
        "tradeable": (not restricted) and (_is_main_board(instrument) if instrument else True),
    }
