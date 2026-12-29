"""Cash, holding and fee rules shared by the planner, the ledger and the replay."""

from __future__ import annotations

from dataclasses import dataclass

BUY_FEE_RATE = 0.0003   # 0.03% brokerage (min 5 RMB when applied)
SELL_FEE_RATE = 0.0013  # 0.03% brokerage + 0.05%~0.10% stamp duty & slippage budget
MIN_FEE = 5.0
LOT = 100
_EPS = 1e-9


def commission(side: str, amount: float) -> float:
    rate = SELL_FEE_RATE if side == "SELL" else BUY_FEE_RATE
    return round(max(MIN_FEE, amount * rate), 2)


def affordable_shares(price: float, cash: float, want: int | None = None) -> int:
    """Largest whole-lot buy that ``cash`` covers including the commission."""
    if price <= 0 or cash <= MIN_FEE:
        return 0
    n = int(cash / price / LOT) * LOT
    if want is not None:
        n = min(n, want // LOT * LOT)
    while n >= LOT:
        amt = round(n * price, 2)
        if amt + commission("BUY", amt) <= cash + _EPS:
            return n
        n -= LOT
    return 0


@dataclass(frozen=True)
class Fill:
    shares: int
    price: float
    amount: float
    fee: float
    cash_after: float
    clipped: bool = False


def sellable_shares(held: int, locked: int = 0) -> int:
    """Shares free under T+1: those bought on the trading day cannot be sold."""
    return max(held - max(locked, 0), 0)


def settle(side: str, shares: int, price: float, *, cash: float, held: int, clip: bool,
           fee: float | None = None) -> Fill | None:
    """Apply one order against the account.

    ``clip=True`` trims to what is possible and returns ``None`` when nothing
    is; ``clip=False`` raises instead.
    """
    if side == "BUY":
        n = affordable_shares(price, cash, shares) if clip else shares
        if n <= 0:
            return None
        amt = round(n * price, 2)
        f = commission(side, amt) if fee is None else round(fee, 2)
        if amt + f > cash + _EPS:
            raise ValueError(f"现金不足：需 ¥{amt + f:,.2f}（含费用 ¥{f:,.2f}），可用 ¥{cash:,.2f}")
        return Fill(n, price, amt, f, round(cash - amt - f, 2) + 0.0, n < shares)
    n = min(shares, max(held, 0)) if clip else shares
    if n <= 0:
        return None
    if n > held:
        raise ValueError(f"可卖持仓不足：卖出 {n} 股，持有 {max(held, 0)} 股")
    amt = round(n * price, 2)
    f = commission(side, amt) if fee is None else round(fee, 2)
    after = cash + amt - f
    if after < -_EPS:
        if clip:
            return None
        raise ValueError("卖出所得不足以支付费用")
    return Fill(n, price, amt, f, round(after, 2) + 0.0, n < shares)
